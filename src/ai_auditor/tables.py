from __future__ import annotations

import re

from .models import CostItem, Document, DocumentRole, Fragment, stable_id
from .text import parse_number

MONEY = r"(?:\d{1,3}(?:\s\d{3})+|\d+)(?:[,.-]\d+)"
UNITS = r"кв[.]м[.]?|м2|услуга|усл[.] ед|усл[.]ед|шт[.]?|мес[.]?|месяц|оценка|встреча|встречи"
UNIT_RE = re.compile(rf"(?<![\w])({UNITS})(?![\w])", re.IGNORECASE)
MONEY_RE = re.compile(MONEY)
UPD_RE = re.compile(
    rf"(?P<number>\d+)\s+(?P<name>.*?)\s+(?P<unit>{UNITS})\s+"
    rf"(?P<quantity>\d+(?:[.,]\d+)?)\s+"
    rf"(?P<price>{MONEY})\s+(?P<net>{MONEY})\s+"
    rf"Без(?:\s+акциза)?\s+5%\s+(?P<vat>{MONEY})\s+(?P<total>{MONEY})",
    re.IGNORECASE | re.DOTALL,
)


def join_split_money(text: str) -> str:
    lines = text.splitlines()
    replacements: list[tuple[int, int, int, str]] = []
    used: set[tuple[int, int, int]] = set()
    for line_index, line in enumerate(lines):
        for decimal in re.finditer(r"\d+[.]\d+", line):
            candidates = []
            for candidate_line in (line_index - 1, line_index):
                if candidate_line < 0:
                    continue
                for high in re.finditer(r"\d{1,3}(?:[ \t]\d{3})*", lines[candidate_line]):
                    if high.end() < len(lines[candidate_line]) and lines[candidate_line][high.end()] == ".":
                        continue
                    key = (candidate_line, high.start(), high.end())
                    if key in used:
                        continue
                    distance = abs(high.start() - decimal.start())
                    if distance <= 3:
                        candidates.append((distance, candidate_line, high))
            if not candidates:
                continue
            _, candidate_line, high = min(candidates, key=lambda item: item[0])
            used.add((candidate_line, high.start(), high.end()))
            value = high.group().replace(" ", "") + decimal.group()
            replacements.append((candidate_line, high.start(), high.end(), value))
    for line_index, start, end, value in sorted(replacements, reverse=True):
        lines[line_index] = lines[line_index][:start] + value + lines[line_index][end:]
    return "\n".join(lines)


class DeterministicTables:
    def extract(self, documents: list[Document]) -> list[CostItem]:
        items: list[CostItem] = []
        for document in documents:
            if document.role == DocumentRole.CONTRACT:
                items.extend(self._contract(document))
            elif document.role == DocumentRole.UPD:
                items.extend(self._upd(document))
        unique = {}
        for item in items:
            key = (item.kind, item.line_number, item.name, item.quantity, item.amount, item.actual_quantity, item.actual_total)
            unique.setdefault(key, item)
        return list(unique.values())

    @staticmethod
    def _contract(document: Document) -> list[CostItem]:
        items: list[CostItem] = []
        row_pattern = re.compile(
            rf"^\s*(?P<number>\d+(?:[.]\d+)*[.]?)\s+"
            rf"(?P<name>.*?)\s+(?P<unit>{UNITS})\s+"
            rf"(?P<quantity>\d+(?:[.,]\d+)?)\s+"
            rf"(?P<price>{MONEY})(?:\s+(?P<amount>{MONEY}))?\s*$",
            re.IGNORECASE,
        )
        for fragment in document.fragments:
            if fragment.kind != "table":
                continue
            lines = fragment.text.splitlines()
            for line_index, line in enumerate(lines):
                match = row_pattern.match(line)
                if not match:
                    continue
                name = re.sub(r"\s+", " ", match.group("name")).strip(" -–—")
                context: list[str] = []
                for neighbor_index in (line_index - 1, line_index + 1):
                    if neighbor_index < 0 or neighbor_index >= len(lines):
                        continue
                    neighbor = lines[neighbor_index].strip(" \t-–—")
                    if not neighbor or row_pattern.match(neighbor) or MONEY_RE.search(neighbor):
                        continue
                    if re.match(r"^\s*(?:№|п/п|Наименование|Ед\.|Кол-|Цена|Стоимость|Приложение|Калькуляция)", neighbor, re.IGNORECASE):
                        continue
                    context.append(neighbor)
                if context:
                    name = " ".join(context + [name]).strip()
                if not name or "итого" in name.lower() or "конфиденциально" in name.lower():
                    continue
                items.append(CostItem(
                    id=stable_id(document.id, fragment.page, match.group("number"), name),
                    line_number=match.group("number"),
                    name=name,
                    kind="calculation",
                    unit=match.group("unit"),
                    quantity=parse_number(match.group("quantity")),
                    unit_price=parse_number(match.group("price")),
                    amount=parse_number(match.group("amount") or match.group("price")),
                    source=fragment.ref(document.name, quote_limit=16000),
                ))
        if not items:
            items.extend(DeterministicTables._monthly_calculation(document))
        return items

    @staticmethod
    def _contract_row(document: Document, fragment: Fragment, number: str, text: str) -> CostItem | None:
        row = re.match(r"^(\d+(?:[.]\d+)*[.]?)\s+([\s\S]+)$", text.strip())
        if not row or "итого" in text.lower() or "конфиденциально" in text.lower():
            return None
        unit_match = UNIT_RE.search(row.group(2))
        if not unit_match:
            return None
        name = row.group(2)[:unit_match.start()].strip(" \n\t-–—")
        tail = row.group(2)[unit_match.end():]
        quantity_match = re.match(r"\s*(\d+(?:[.,]\d+)?)", tail)
        values = MONEY_RE.findall(tail)
        if not name or not quantity_match or not values:
            return None
        return CostItem(
            id=stable_id(document.id, fragment.page, number, name),
            line_number=number,
            name=name,
            kind="calculation",
            unit=unit_match.group(1),
            quantity=parse_number(quantity_match.group(1)),
            unit_price=parse_number(values[-2]) if len(values) >= 2 else None,
            amount=parse_number(values[-1]),
            source=fragment.ref(document.name, quote_limit=16000),
        )

    @staticmethod
    def _monthly_calculation(document: Document) -> list[CostItem]:
        items: list[CostItem] = []
        months = "январь|февраль|март|апрель|май|июнь|июль|август|сентябрь|октябрь|ноябрь|декабрь"
        pattern = re.compile(rf"({months})\s+(месяц)\s+(\d+)\s+({MONEY})", re.IGNORECASE)
        for fragment in document.fragments:
            if fragment.kind not in {"text", "table", "ocr"}:
                continue
            for match in pattern.finditer(fragment.text):
                month = match.group(1)
                items.append(CostItem(
                    id=stable_id(document.id, fragment.page, month),
                    line_number=month,
                    name=f"Оказание услуг в {month}",
                    kind="calculation",
                    unit="месяц",
                    quantity=parse_number(match.group(3)),
                    amount=parse_number(match.group(4)),
                    source=fragment.ref(document.name, quote_limit=16000),
                ))
        return items

    @staticmethod
    def _upd(document: Document) -> list[CostItem]:
        items: list[CostItem] = []
        for fragment in document.fragments:
            if fragment.kind not in {"text", "table", "ocr"}:
                continue
            joined = join_split_money(fragment.text)
            text = re.sub(r"00-\d{6,8}\s*", "", joined)
            first_row = re.search(r"(?m)^\s*1\s+", text)
            if first_row:
                text = text[first_row.start():]
            for match in UPD_RE.finditer(text):
                name = re.sub(r"\s+", " ", match.group("name")).strip(" -–—\n")
                for keyword in ("Аренда", "Конфигурация", "Организационный", "Регистрационный", "Комплекс"):
                    if keyword in name:
                        name = name[name.index(keyword):]
                        break
                if not name or normalize_total_name(name):
                    continue
                items.append(CostItem(
                    id=stable_id(document.id, fragment.page, match.group("number"), name),
                    line_number=match.group("number"),
                    name=name,
                    kind="upd",
                    unit=match.group("unit"),
                    actual_quantity=parse_number(match.group("quantity")),
                    actual_unit_price=parse_number(match.group("price")),
                    actual_amount=parse_number(match.group("net")),
                    actual_total=parse_number(match.group("total")),
                    vat_amount=parse_number(match.group("vat")),
                    source=fragment.ref(document.name, quote_limit=16000),
                ))
        unique = {}
        for item in items:
            unique.setdefault((item.line_number, item.name, item.actual_total), item)
        return list(unique.values())


def normalize_total_name(name: str) -> bool:
    normalized = re.sub(r"\s+", " ", name.lower()).strip()
    return normalized.startswith(("всего", "итого"))


def verify_items(items: list[CostItem]) -> list[CostItem]:
    for item in items:
        source_text = item.source.quote
        candidates = {
            value for value in (parse_number(match) for match in MONEY_RE.findall(source_text))
            if value is not None
        }
        for field in (
            "quantity", "unit_price", "amount", "actual_quantity",
            "actual_unit_price", "actual_amount", "actual_total", "vat_amount",
        ):
            value = getattr(item, field)
            if value is None:
                continue
            if any(abs(value - candidate) < 0.001 for candidate in candidates):
                continue
            if any(abs(value / 100 - candidate) < 0.001 for candidate in candidates):
                setattr(item, field, value / 100)
                continue
            if any(abs(value * 100 - candidate) < 0.001 for candidate in candidates):
                setattr(item, field, value * 100)
                continue
            setattr(item, field, None)
            item.verified = False
    return items
