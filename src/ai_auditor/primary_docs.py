from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .models import CostItem, Document, DocumentRole, Finding, Fragment, Severity, SourceRef, stable_id
from .text import MONTHS, MONTH_NAMES, lexical_similarity, money, normalize_text, parse_dates, parse_decimal

MONEY = r"(?:\d{1,3}(?:[ \u00a0]\d{3})+|\d+)(?:[,.-]\d{2})"
UNITS = r"кв[.]м[.]?|м2|услуга|усл[.]?\s*ед[.]?|шт[.]?|мес[.]?|месяц|мероприятие|оценка|встреча|встречи"
FINANCIAL_ROW_RE = re.compile(
    rf"^\s*(?P<number>\d+(?:[.]\d+)*[.]?)\s+.*?\b(?P<unit>{UNITS})\s+"
    rf"(?P<quantity>\d+(?:[.,]\d+)?)\s+(?P<planned>{MONEY})\s+.*?"
    rf"(?P<actual>{MONEY})\s+(?P<pages>\d+(?:\s*[-,]\s*\d+)*)\b",
    re.IGNORECASE,
)
ACT_ROW_RE = re.compile(
    rf"^\s*(?P<number>\d+(?:[.]\d+)*[.]?)\s+.*?\b(?P<unit>{UNITS})\s+"
    rf"(?P<quantity>\d+(?:[.,]\d+)?)\s+(?P<price>{MONEY})\s+(?P<planned>{MONEY})\s+"
    rf"(?P<actual_quantity>-|\d+(?:[.,]\d+)?)\s+"
    rf"(?P<actual_price>-|{MONEY})\s+(?P<actual>-|{MONEY})(?=\s|$)",
    re.IGNORECASE,
)


@dataclass
class FinancialRow:
    number: str
    name: str
    unit: str
    quantity: Decimal
    planned: Decimal
    actual: Decimal
    pages: list[int]
    references: str
    company: str
    document: Document
    fragment: Fragment

    @property
    def source(self) -> SourceRef:
        return self.fragment.ref(self.document.name, quote_limit=16000)

    def cost_item(self) -> CostItem:
        return CostItem(
            id=stable_id("financial-row", self.document.id, self.fragment.page, self.number, self.name),
            line_number=self.number,
            name=self.name,
            kind="financial",
            unit=self.unit,
            quantity=float(self.quantity),
            amount=float(self.planned),
            actual_quantity=float(self.quantity),
            actual_amount=float(self.actual),
            source=self.source,
        )


@dataclass
class ActRow:
    number: str
    name: str
    unit: str
    quantity: Decimal
    planned: Decimal
    actual_quantity: Decimal
    actual: Decimal
    document: Document
    fragment: Fragment

    @property
    def source(self) -> SourceRef:
        return self.fragment.ref(self.document.name, quote_limit=16000)

    def cost_item(self) -> CostItem:
        return CostItem(
            id=stable_id("act-row", self.document.id, self.fragment.page, self.number, self.name),
            line_number=self.number,
            name=self.name,
            kind="act",
            unit=self.unit,
            quantity=float(self.quantity),
            unit_price=float(self.planned / self.quantity) if self.quantity else None,
            amount=float(self.planned),
            actual_quantity=float(self.actual_quantity),
            actual_amount=float(self.actual),
            actual_unit_price=float(self.actual / self.actual_quantity) if self.actual_quantity else None,
            source=self.source,
        )


@dataclass
class PageRecord:
    document: Document
    page: int
    text: str
    fragments: list[Fragment]

    @property
    def normalized(self) -> str:
        return flat_text(self.text)

    def ref(self, needle: str = "") -> SourceRef:
        candidates = [fragment for fragment in self.fragments if fragment.kind != "image"]
        if needle:
            normalized_needle = normalize_text(needle)
            matching = [fragment for fragment in candidates if normalized_needle in normalize_text(fragment.text)]
            if matching:
                candidates = matching
        fragment = max(candidates, key=lambda item: len(item.text), default=self.fragments[0])
        return fragment.ref(self.document.name, quote_limit=5000)


def flat_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("\u00a0", " ")).strip()


def identifier(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).upper().replace("Ё", "Е")
    value = re.sub(r"[^0-9A-ZА-Я-]", "", value)
    return value


def decimal_value(value: str) -> Decimal:
    return parse_decimal(value) or Decimal(0)


def page_numbers(value: str) -> list[int]:
    result: list[int] = []
    for part in re.split(r"\s*,\s*", value):
        if "-" in part:
            start, end = [int(item.strip()) for item in part.split("-", 1)]
            if 0 < start <= end <= 10000 and end - start < 500:
                result.extend(range(start, end + 1))
        elif part.strip().isdigit():
            result.append(int(part))
    return list(dict.fromkeys(result))


def row_name(lines: list[str], match: re.Match[str], unit_start: int, full_lines: bool = False) -> str:
    parts: list[str] = []
    for line_index, line in enumerate(lines):
        left = line.strip() if full_lines and line_index < len(lines) - 1 else (line[:unit_start].strip() if len(line) > unit_start else line.strip())
        left = re.sub(r"^\s*\d+(?:[.]\d+)*[.]?\s*", "", left).strip(" -–—")
        normalized = normalize_text(left)
        if not left or len(left) < 3:
            continue
        if re.fullmatch(r"[\d\s.,/-]+", left):
            continue
        if re.search(r"бух|справка|счет|счёт|с[\\/]ф|оферта|п\s*[/\\]\s*п|табель|рабочего времени", normalized):
            continue
        if re.search(r"наименование|измерени|калькуляц|стоимость|кол-|фактическ|предусмотрено|итого|всего|оператор эдо", normalized):
            continue
        if left not in parts:
            parts.append(left)
    inline = match.group(0)[match.start(0):match.start("unit")]
    inline = re.sub(r"^\s*\d+(?:[.]\d+)*[.]?\s*", "", inline).strip(" -–—")
    if len(inline) > 2 and inline not in parts:
        parts.append(inline)
    return re.sub(r"\s+", " ", " ".join(parts)).strip(" -–—")


def act_row_name(lines: list[str], match: re.Match[str]) -> str:
    inline = match.group(0)[:match.start("unit")]
    inline = re.sub(r"^\s*\d+(?:[.]\d+)*[.]?\s*", "", inline).strip(" -–—")
    if len(inline) > 2:
        return flat_text(inline)
    for line in reversed(lines[:-1]):
        candidate = flat_text(line).strip(" -–—")
        if len(candidate) < 4 or ACT_ROW_RE.match(line) or re.search(MONEY, candidate):
            continue
        if re.search(r"наименование|предусмотрено|фактически|стоимость|кол-во", candidate, re.IGNORECASE):
            continue
        return candidate
    return ""


def parse_financial_rows(document: Document) -> list[FinancialRow]:
    rows: list[FinancialRow] = []
    for fragment in document.fragments:
        if fragment.kind != "table" or "фактическ" not in normalize_text(fragment.text):
            continue
        lines = fragment.text.splitlines()
        matches = [(index, FINANCIAL_ROW_RE.match(line)) for index, line in enumerate(lines)]
        matches = [(index, match) for index, match in matches if match]
        for position, (line_index, match) in enumerate(matches):
            start = (matches[position - 1][0] + line_index) // 2 if position else 0
            end = (line_index + matches[position + 1][0]) // 2 if position + 1 < len(matches) else len(lines)
            block_lines = lines[start:end]
            block = "\n".join(block_lines)
            name = row_name(block_lines, match, match.start("unit"))
            if not name or normalize_text(name).startswith("итого"):
                continue
            tail = lines[line_index][match.end():]
            company = flat_text(tail)[:150]
            if not company and "штатные" in normalize_text(block):
                company = "Штатные сотрудники"
            rows.append(FinancialRow(
                number=match.group("number").rstrip("."),
                name=name,
                unit=match.group("unit"),
                quantity=decimal_value(match.group("quantity")),
                planned=decimal_value(match.group("planned")),
                actual=decimal_value(match.group("actual")),
                pages=page_numbers(match.group("pages")),
                references=flat_text(block),
                company=company,
                document=document,
                fragment=fragment,
            ))
    unique: dict[tuple[object, ...], FinancialRow] = {}
    for row in rows:
        unique.setdefault((row.fragment.page, row.number, row.name, row.actual), row)
    return list(unique.values())


def parse_act_rows(document: Document) -> list[ActRow]:
    rows: list[ActRow] = []
    for fragment in document.fragments:
        if fragment.kind != "table" or "фактически" not in normalize_text(fragment.text):
            continue
        lines = fragment.text.splitlines()
        matches = [(index, ACT_ROW_RE.match(line)) for index, line in enumerate(lines)]
        matches = [(index, match) for index, match in matches if match]
        for position, (line_index, match) in enumerate(matches):
            start = (matches[position - 1][0] + line_index) // 2 if position else 0
            end = (line_index + matches[position + 1][0]) // 2 if position + 1 < len(matches) else len(lines)
            name = act_row_name(lines[start:line_index + 1], match)
            if not name:
                continue
            actual_quantity = decimal_value(match.group("actual_quantity"))
            actual = decimal_value(match.group("actual"))
            rows.append(ActRow(
                number=match.group("number").rstrip("."),
                name=name,
                unit=match.group("unit"),
                quantity=decimal_value(match.group("quantity")),
                planned=decimal_value(match.group("planned")),
                actual_quantity=actual_quantity,
                actual=actual,
                document=document,
                fragment=fragment,
            ))
    return rows


def document_references(text: str) -> dict[str, list[str]]:
    text = flat_text(text)
    patterns = {
        "offer": r"(?:сч[её]т\s*[- ]\s*оферта|с\s*[-/]\s*о)\s*№?\s*([0-9A-ZА-ЯЁ-]{3,})",
        "invoice_fact": r"(?:с\s*[/\\]\s*ф|сч[её]т\s*-\s*фактура)\s*№?\s*([0-9A-ZА-ЯЁ-]+)",
        "act": r"\bакт\s*№\s*([0-9A-ZА-ЯЁ-]+)",
        "invoice": r"(?<![-])\bсч[её]т(?:\s+на\s+оплату)?\s*№\s*([0-9A-ZА-ЯЁ-]+)",
        "payment": r"(?:п\s*[/\\]\s*п|\bпп\b|плат[её]жное\s+поручение)\s*[,№\s]*([0-9]{1,12})",
    }
    return {
        kind: list(dict.fromkeys(identifier(value) for value in re.findall(pattern, text, re.IGNORECASE) if re.search(r"\d", value)))
        for kind, pattern in patterns.items()
    }


def document_date(text: str, role: DocumentRole) -> date | None:
    text = flat_text(text)
    if role == DocumentRole.INVOICE:
        match = re.search(r"сч[её]т\s+на\s+оплату\s*№.*?от\s*([^.,;]{1,45})", text, re.IGNORECASE)
    elif role == DocumentRole.ACT:
        header = text[:400]
        named = re.search(r"[«\"']?\s*\d{1,2}\s*[»\"']?\s*(?:" + "|".join(MONTHS) + r")\s+\d{4}", header, re.IGNORECASE)
        if named:
            found = parse_dates(re.sub(r"[«»\"']", " ", named.group(0)))
            return found[0] if found else None
        numeric = re.search(r"\d{1,2}[.]\d{1,2}[.]\d{4}", header)
        found = parse_dates(numeric.group(0)) if numeric else []
        return found[0] if found else None
    else:
        match = None
    if match:
        found = parse_dates(match.group(1) if role == DocumentRole.INVOICE else match.group(0))
        if found:
            return found[0]
    return None


def period_from_documents(documents: list[Document]) -> tuple[int, int] | None:
    for role in (DocumentRole.FINANCIAL_REPORT, DocumentRole.CONTENT_REPORT, DocumentRole.ACT):
        for document in documents:
            if document.role != role:
                continue
            text = flat_text("\n".join(fragment.text for fragment in document.fragments[:40]))
            match = re.search(r"период\s*:?[ ]*(\d{1,2}[.]\d{1,2}[.]\d{4})\s*[-–—]\s*(\d{1,2}[.]\d{1,2}[.]\d{4})", text, re.IGNORECASE)
            if match:
                dates = parse_dates(match.group(0))
                if len(dates) == 2 and dates[0].year == dates[1].year and dates[0].month == dates[1].month:
                    return dates[0].year, dates[0].month
            match = re.search(r"за\s+(" + "|".join(MONTHS) + r")\s+(\d{4})", text, re.IGNORECASE)
            if match:
                return int(match.group(2)), MONTHS[match.group(1).lower()]
    return None


class PrimaryDocumentAuditor:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.financials = [document for document in documents if document.role == DocumentRole.FINANCIAL_REPORT]
        self.rows = [row for document in self.financials for row in parse_financial_rows(document)]
        self.acts = [row for document in documents if document.role == DocumentRole.ACT for row in parse_act_rows(document)]
        self.pages = self._index_pages()
        self.period = period_from_documents(documents)

    def cost_items(self) -> list[CostItem]:
        return [row.cost_item() for row in self.rows] + [row.cost_item() for row in self.acts]

    def _index_pages(self) -> list[PageRecord]:
        result = []
        for document in self.financials:
            grouped: dict[int, list[Fragment]] = {}
            for fragment in document.fragments:
                if fragment.kind in {"text", "ocr", "table"} and fragment.text.strip():
                    grouped.setdefault(fragment.page, []).append(fragment)
            for page, fragments in grouped.items():
                ordinary = [fragment for fragment in fragments if fragment.kind in {"text", "ocr"}]
                selected = ordinary or fragments
                result.append(PageRecord(document, page, "\n".join(fragment.text for fragment in selected), selected))
        return result

    def finding(self, check_id: str, title: str, explanation: str, expected: str, actual: str,
                evidence: list[SourceRef], severity: Severity = Severity.HIGH) -> Finding:
        return Finding(
            id=stable_id(check_id, *(ref.fragment_id for ref in evidence), expected, actual),
            check_id=check_id,
            type="primary_document" if check_id.startswith("primary.") else "cross_document",
            severity=severity,
            title=title,
            explanation=explanation,
            expected=expected,
            actual=actual,
            confidence=0.96,
            manual_review=False,
            evidence=evidence,
        )

    def linked_pages(self, row: FinancialRow, kinds: set[str] | None = None) -> list[PageRecord]:
        references = document_references(row.references)
        result = []
        for page in self.pages:
            identities = document_references(page.text)
            for kind, values in references.items():
                if kinds and kind not in kinds:
                    continue
                if page.page == row.fragment.page:
                    continue
                if set(values).intersection(identities.get(kind, [])):
                    result.append(page)
                    break
        return result

    def audit(self) -> list[Finding]:
        findings: list[Finding] = []
        findings.extend(self._page_links())
        findings.extend(self._accounting())
        findings.extend(self._offers_and_payments())
        findings.extend(self._act_consistency())
        findings.extend(self._periods())
        findings.extend(self._explanatory_letters())
        return self._unique(findings)

    def _page_links(self) -> list[Finding]:
        findings = []
        for row in self.rows:
            if not row.pages:
                continue
            if not document_references(row.references)["offer"] and not document_references(row.references)["invoice_fact"] and not document_references(row.references)["act"] and not document_references(row.references)["invoice"]:
                continue
            linked = self.linked_pages(row, {"offer", "invoice_fact", "act", "invoice", "payment"})
            if linked and not any(page.page in row.pages for page in linked):
                actual_pages = sorted({page.page for page in linked})
                findings.append(self.finding(
                    "primary.page_reference",
                    f"Неверная ссылка на страницы первичных документов: {row.name}",
                    "Документы с реквизитами из этой строки находятся на других страницах финансового отчёта.",
                    ", ".join(map(str, row.pages)),
                    ", ".join(map(str, actual_pages)),
                    [row.source] + [page.ref() for page in linked[:3]],
                ))
        return findings

    def _accounting(self) -> list[Finding]:
        findings = []
        accounting_pages = [page for page in self.pages if "бухгалтерская справка" in normalize_text(page.text)]
        for row in self.rows:
            declared = {value.isoformat() for raw in re.findall(r"бух[.]?\s*справка\s+от\s*(\d{1,2}[.]\d{1,2}[.]\d{2,4})", row.references, re.IGNORECASE) for value in parse_dates(raw)}
            actual_dates = sorted({parse_dates(page.text[:250])[0].isoformat() for page in accounting_pages if parse_dates(page.text[:250])})
            if declared and actual_dates and not declared.intersection(actual_dates):
                findings.append(self.finding(
                    "primary.accounting_date",
                    "Дата бухгалтерской справки не совпадает с реквизитами таблицы",
                    "В строке калькуляции и в приложенной бухгалтерской справке указаны разные даты.",
                    ", ".join(dict.fromkeys(declared)), ", ".join(actual_dates),
                    [row.source] + [page.ref("Бухгалтерская справка") for page in accounting_pages[:1]],
                ))
                break
        for page in accounting_pages:
            applications = list(dict.fromkeys(re.findall(r"заявк[а-яё]*\s*№\s*([0-9A-ZА-Я-]+)", page.text, re.IGNORECASE)))
            if len(applications) > 1:
                findings.append(self.finding(
                    "primary.application_mismatch",
                    "В бухгалтерской справке указаны разные номера заявок",
                    "Один документ относит расходы к разным заявкам; необходимо единообразно указать основание.",
                    applications[0], ", ".join(applications[1:]), [page.ref("Заявке")],
                ))
        staff_rows = [row for row in self.rows if "штатные" in normalize_text(row.company)]
        if staff_rows:
            calculated = sum((row.actual for row in staff_rows), Decimal(0))
            for page in self.pages:
                normalized = page.normalized
                match = re.search(rf"итого\s+стоимость\s*[(]?с\s*НДС[)]?.*?({MONEY})", normalized, re.IGNORECASE)
                if not match:
                    continue
                reported = decimal_value(match.group(1))
                if reported > 100 and abs(reported - calculated) > Decimal("0.02"):
                    findings.append(self.finding(
                        "primary.accounting_total",
                        "Сумма расходов штатных специалистов не совпадает с бухгалтерским расчётом",
                        "Сумма фактических затрат по строкам со ссылкой на бухгалтерскую справку отличается от итогового расчёта в приложении.",
                        money(calculated), money(reported),
                        [row.source for row in staff_rows] + [page.ref("Итого стоимость")],
                    ))
                    break
        return findings

    def _offers_and_payments(self) -> list[Finding]:
        findings = []
        offers = {
            id(page): document_references(page.text)["offer"]
            for page in self.pages
            if page.page not in {row.fragment.page for row in self.rows}
            and "счет-оферта является" in normalize_text(page.text)
        }
        all_offer_ids = {value for values in offers.values() for value in values}
        invoice_pages = [page for page in self.pages if re.search(r"сч[её]т\s+на\s+оплату", page.text, re.IGNORECASE)]
        payment_pages = [page for page in self.pages if re.search(r"плат[её]жное\s+поручение", page.text, re.IGNORECASE)]
        invoice_ids = {value for page in invoice_pages for value in document_references(page.text)["invoice"]}
        invoice_ids.update(value for page in invoice_pages for value in document_references(page.text)["offer"])
        for row in self.rows:
            references = document_references(row.references)
            invoice_amounts = self._period_amounts(self.linked_pages(row, {"invoice", "invoice_fact"}))
            if invoice_amounts and all(abs(row.actual - value) > Decimal("0.02") for value in invoice_amounts):
                linked = self.linked_pages(row, {"invoice", "invoice_fact"})
                findings.append(self.finding(
                    "primary.invoice_amount", f"Сумма затрат не совпадает с первичными документами: {row.name}",
                    "Фактическая стоимость в финансовой таблице отличается от стоимости за отчётный период в связанном счёте или счёте-фактуре.",
                    money(min(invoice_amounts)), money(row.actual), [row.source] + [page.ref() for page in linked[:2]],
                ))
            actual_offers = {value for values in offers.values() for value in values}
            for expected in references["offer"]:
                if actual_offers and expected not in all_offer_ids:
                    linked = [page for page in self.pages if offers.get(id(page))]
                    findings.append(self.finding(
                        "primary.offer_mismatch",
                        "Счёт-оферта не совпадает с реквизитами таблицы",
                        "Номер счёта-оферты в приложении отличается от номера, указанного в финансовой таблице.",
                        expected, ", ".join(sorted(actual_offers)),
                        [row.source] + [page.ref(expected) for page in linked[:2]],
                    ))
            for invoice in references["invoice"]:
                related_payments = [page for page in payment_pages if re.search(rf"сч[её]?[.]?\s*№\s*{re.escape(invoice)}(?!\d)", page.text, re.IGNORECASE)]
                if payment_pages and invoice in invoice_ids and not related_payments:
                    invoice_page = next(page for page in invoice_pages if invoice in document_references(page.text)["invoice"])
                    findings.append(self.finding(
                        "primary.payment_missing",
                        f"Не найдено платёжное поручение по счёту {invoice}",
                        "Счёт приложен, но ни одно назначение платежа в финансовом отчёте не ссылается на его номер.",
                        f"Платёж по счёту {invoice}", "Подтверждающий платёж не найден",
                        [row.source, invoice_page.ref(invoice)],
                    ))
        for page in payment_pages:
            normalized = page.normalized
            for invoice in re.findall(r"(?:оплата\s+по|по)\s+сч[её]?[.]?\s*№\s*([0-9A-ZА-Я-]+)", normalized, re.IGNORECASE):
                invoice = identifier(invoice)
                if invoice_ids and invoice not in invoice_ids:
                    findings.append(self.finding(
                        "primary.invoice_missing",
                        f"Платёж ссылается на отсутствующий счёт {invoice}",
                        "В приложениях финансового отчёта не найден счёт с номером из назначения платежа.",
                        f"Счёт {invoice} в составе приложений", "Счёт не найден", [page.ref(invoice)],
                    ))
        return findings

    def _act_consistency(self) -> list[Finding]:
        findings = []
        for row in self.rows:
            scored = []
            for act in self.acts:
                similarity = lexical_similarity(row.name, act.name)
                row_letter = re.search(r"\b([SML])\s+письм", row.name, re.IGNORECASE)
                act_letter = re.search(r"\b([SML])\s+письм", act.name, re.IGNORECASE)
                score = similarity * 2
                if row_letter and act_letter and row_letter.group(1).lower() != act_letter.group(1).lower():
                    score -= 1.5
                if row.quantity == act.actual_quantity and similarity >= 0.18:
                    score += 0.15
                if abs(row.actual - act.actual) <= Decimal("0.02") and similarity >= 0.1:
                    score += 0.25
                if row.number == act.number:
                    score += 0.5
                scored.append((score, similarity, act))
            scored.sort(key=lambda item: item[0], reverse=True)
            if not scored or scored[0][0] < 0.35 or scored[0][1] < 0.06:
                continue
            _, _, act = scored[0]
            act_text = flat_text("\n".join(fragment.text for fragment in act.document.fragments if fragment.kind != "image"))
            unconfirmed_match = re.search(rf"неподтвержд[её]нные\s+расходы\s+({MONEY})", act_text, re.IGNORECASE)
            unconfirmed_clause = re.search(r"по\s+пункту\s+(\d+(?:[.]\d+)*)\s+калькуляции", act_text, re.IGNORECASE)
            applies_to_row = unconfirmed_clause and act.number == unconfirmed_clause.group(1)
            unconfirmed = decimal_value(unconfirmed_match.group(1)) if unconfirmed_match and applies_to_row else Decimal(0)
            confirmed_actual = act.actual - unconfirmed if unconfirmed and act.actual >= unconfirmed else act.actual
            if row.actual > 0 and act.actual == 0:
                findings.append(self.finding(
                    "financial.unplanned_service",
                    f"Расходы не подтверждены фактическим объёмом в акте: {row.name}",
                    "В финансовом отчёте заявлены затраты, а в соответствующей строке акта фактические количество и стоимость обозначены прочерками.",
                    money(row.actual), money(act.actual), [row.source, act.source],
                ))
            elif row.actual > 0 and act.actual > 0 and not (
                abs(row.actual - act.actual) <= Decimal("0.02") and row.quantity == act.actual_quantity
            ) and (
                abs(row.actual - confirmed_actual) > Decimal("0.02") or row.quantity != act.actual_quantity
            ):
                findings.append(self.finding(
                    "financial.act_quantity",
                    f"Количество или стоимость услуги различаются в отчёте и акте: {row.name}",
                    "Детерминированное сопоставление строк выявило различие фактических значений с учётом неподтверждённых расходов акта.",
                    f"{row.quantity}; {money(row.actual)}", f"{act.actual_quantity}; {money(confirmed_actual)}",
                    [row.source, act.source],
                ))
        return findings

    def _periods(self) -> list[Finding]:
        if not self.period:
            return []
        year, month = self.period
        findings = []
        salary_in_period = any(
            "заработная плата" in normalize_text(page.text)
            and "аванс" not in normalize_text(page.text)
            and parse_dates(page.normalized[:180])
            and (parse_dates(page.normalized[:180])[0].year, parse_dates(page.normalized[:180])[0].month) == (year, month)
            for page in self.pages
        )
        for page in self.pages:
            text = page.normalized
            normalized = normalize_text(text)
            if "табель" in normalized and "отчетный период" in normalized:
                dates = parse_dates(text[:1200])
                period_dates = [value for value in dates if value.year > 2000]
                if len(period_dates) >= 2 and all((value.year, value.month) != (year, month) for value in period_dates[:2]):
                    period_dates = sorted(period_dates[:2])
                    findings.append(self.finding(
                        "primary.timesheet_period", "Табель составлен за другой отчётный период",
                        "Период в табеле учёта рабочего времени не совпадает с периодом финансового отчёта.",
                        f"{month:02d}.{year}", f"{period_dates[0].isoformat()} — {period_dates[1].isoformat()}",
                        [page.ref("ТАБЕЛЬ")],
                    ))
            if "платежное поручение" not in normalized and "платежное поручение" not in normalized.replace("ё", "е"):
                continue
            payment_dates = parse_dates(text[:180])
            payment_date = payment_dates[0] if payment_dates else None
            if "заработная плата" in normalized and "аванс" not in normalized and payment_date and (payment_date.year, payment_date.month) == (year, month):
                findings.append(self.finding(
                    "primary.salary_period", "Платёж заработной платы относится к предыдущему месяцу",
                    "Заработная плата, выплаченная внутри отчётного месяца, обычно относится к предыдущему месяцу и требует исключения или обоснования.",
                    f"Расходы за {month:02d}.{year}", f"Выплата {payment_date.isoformat()}", [page.ref("Заработная плата")],
                ))
            if "единый налоговый платеж" in normalized and salary_in_period and payment_date and (payment_date.year, payment_date.month) == (year, month):
                findings.append(self.finding(
                    "primary.tax_period", "Налоговый платёж внутри отчётного месяца требует проверки периода",
                    "ЕНП, уплаченный внутри отчётного месяца, может относиться к обязательствам предыдущего периода.",
                    f"Расходы за {month:02d}.{year}", f"Платёж {payment_date.isoformat()}", [page.ref("Единый налоговый")],
                ))
            if "подписк" in normalized:
                found_months = {MONTHS[name] for name in MONTHS if re.search(rf"\b{name}\b", normalized)}
                found_months -= {12} if "декабр" not in normalized else set()
                if len(found_months) >= 2 and month not in found_months:
                    findings.append(self.finding(
                        "primary.subscription_period", "Подписка оплачена за другой период",
                        "В назначении платежа указаны месяцы вне отчётного периода.",
                        f"{month:02d}.{year}", ", ".join(MONTH_NAMES[value] for value in sorted(found_months)),
                        [page.ref("подписк")],
                    ))
        return findings

    def _explanatory_letters(self) -> list[Finding]:
        findings = []
        for page in self.pages:
            if "пояснительн" not in normalize_text(page.text):
                continue
            match = re.search(r"составила\s*(\d[\d ]*)(?:[,.-](\d{2})|.{0,250}?рублей\s+(\d{2})\s+коп)", page.normalized, re.IGNORECASE)
            if not match:
                continue
            kopecks = match.group(2) or match.group(3) or "0"
            actual = Decimal(match.group(1).replace(" ", "")) + Decimal(kopecks) / 100
            for row in self.rows:
                if not row.company or lexical_similarity(row.company, page.text) < 0.005:
                    continue
                linked = self.linked_pages(row, {"invoice", "invoice_fact", "act"})
                amounts = self._period_amounts(linked)
                if amounts and all(abs(actual - value) > Decimal("0.02") for value in amounts):
                    findings.append(self.finding(
                        "primary.explanatory_amount", "Сумма в пояснительном письме не совпадает с первичными документами",
                        "Пояснение содержит сумму, отличную от стоимости услуги за отчётный период в связанных первичных документах.",
                        money(min(amounts)), money(actual), [row.source, page.ref("составила")],
                    ))
                    break
        return findings

    def _period_amounts(self, pages: list[PageRecord]) -> set[Decimal]:
        values: set[Decimal] = set()
        for page in pages:
            normalized = page.normalized
            if self.period:
                year, month = self.period
                month_name = MONTH_NAMES[month]
                for match in re.finditer(month_name[:-1] + r"[а-я]*", normalized, re.IGNORECASE):
                    window = normalized[match.start():match.start() + 500]
                    if str(year) not in window:
                        continue
                    for value in re.findall(MONEY, window):
                        parsed = decimal_value(value)
                        if parsed >= 1000:
                            values.add(parsed)
                            break
            match = re.search(rf"всего\s+к\s+оплате\s*:?[ ]*({MONEY})", normalized, re.IGNORECASE)
            if match and not values:
                values.add(decimal_value(match.group(1)))
        return values

    def invoice_findings(self) -> list[Finding]:
        if not self.period:
            return []
        year, month = self.period
        findings = []
        for document in self.documents:
            if document.role != DocumentRole.INVOICE:
                continue
            text = flat_text("\n".join(fragment.text for fragment in document.fragments if fragment.kind != "image"))
            normalized = normalize_text(text)
            match = re.search(r"[(]?за\s+(" + "|".join(MONTHS) + r")[)]?", normalized)
            if match and MONTHS[match.group(1)] != month:
                source = next(fragment for fragment in document.fragments if fragment.kind != "image")
                findings.append(self.finding(
                    "date.invoice_period", "Счёт выставлен за другой отчётный период",
                    "Наименование услуги в счёте содержит месяц, не совпадающий с отчётным периодом.",
                    f"{month:02d}.{year}", match.group(1), [source.ref(document.name, quote_limit=5000)],
                ))
        return findings

    @staticmethod
    def _unique(findings: list[Finding]) -> list[Finding]:
        unique: dict[tuple[str, str, str], Finding] = {}
        for finding in findings:
            key = (finding.check_id, finding.expected, finding.actual)
            unique.setdefault(key, finding)
        return list(unique.values())
