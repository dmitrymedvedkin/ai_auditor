from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from datetime import date
from difflib import get_close_matches
from pathlib import Path

import imagehash
from PIL import Image

from .formal import FormalAuditor
from .models import (
    CostItem, Document, DocumentRole, Finding, Fragment, Severity, SourceRef, stable_id,
)
from .primary_docs import PrimaryDocumentAuditor, document_date
from .text import MONTHS, lexical_similarity, money, normalize_text, parse_dates, parse_number

MONEY_PATTERN = r"(?:\d{1,3}(?:\s\d{3})+|\d+)(?:[,.-]\d{2})?"


class RuleEngine:
    def __init__(self, primary: PrimaryDocumentAuditor | None = None) -> None:
        self.primary = primary

    def audit(self, documents: list[Document], items: list[CostItem]) -> list[Finding]:
        findings: list[Finding] = []
        primary = self.primary or PrimaryDocumentAuditor(documents)
        findings.extend(primary.audit())
        findings.extend(primary.invoice_findings())
        findings.extend(FormalAuditor(documents, items, primary).audit())
        findings.extend(self._completeness(documents))
        for item in items:
            findings.extend(self._arithmetic(item))
        findings.extend(self._cross_document(documents, items))
        findings.extend(self._totals(documents, items))
        findings.extend(self._periods(documents))
        findings.extend(self._special_rules(documents))
        findings.extend(self._image_duplicates(documents))
        return self._deduplicate(findings)

    @staticmethod
    def _completeness(documents: list[Document]) -> list[Finding]:
        roles = {document.role for document in documents}
        required = {
            DocumentRole.CONTRACT: "Договор с ТЗ и калькуляцией",
            DocumentRole.CONTENT_REPORT: "Содержательный отчёт",
            DocumentRole.FINANCIAL_REPORT: "Финансовый отчёт",
        }
        findings = [
            Finding(
                id=stable_id("completeness", role), check_id="completeness.document",
                type="completeness", severity=Severity.CRITICAL,
                title=f"Отсутствует: {title}",
                explanation="В загруженном комплекте не найден обязательный тип документа.",
                expected=title, actual="Документ не найден", confidence=0.95,
                recommendation="Добавить документ или вручную указать его тип.",
            )
            for role, title in required.items() if role not in roles
        ]
        if not roles.intersection({DocumentRole.ACT, DocumentRole.UPD}):
            findings.append(Finding(
                id=stable_id("completeness", "acceptance"), check_id="completeness.acceptance",
                type="completeness", severity=Severity.HIGH,
                title="Отсутствует документ о приёмке",
                explanation="Не найден акт сдачи-приёмки или УПД.",
                expected="Акт или УПД", actual="Документ не найден", confidence=0.95,
                recommendation="Добавить документ о приёмке.",
            ))
        return findings

    @staticmethod
    def _arithmetic(item: CostItem) -> list[Finding]:
        if not item.verified:
            return []
        findings: list[Finding] = []
        for prefix, quantity, price, amount in (
            ("planned", item.quantity, item.unit_price, item.amount),
            ("actual", item.actual_quantity, item.actual_unit_price, item.actual_amount),
        ):
            if quantity is None or price is None or amount is None:
                continue
            expected = round(quantity * price, 2)
            tolerance = max(0.05, abs(amount) * 0.00001)
            if abs(expected - amount) > tolerance:
                findings.append(Finding(
                    id=stable_id("arithmetic", item.id, prefix),
                    check_id=f"arithmetic.{prefix}", type="arithmetic",
                    severity=Severity.HIGH,
                    title=f"Стоимость не равна количеству × ставке: {item.name}",
                    explanation=(
                        f"Для позиции {item.line_number or 'без номера'}: "
                        f"{quantity} × {money(price)} = {money(expected)}, "
                        f"в документе указано {money(amount)}."
                    ),
                    expected=money(expected), actual=money(amount), confidence=0.99,
                    manual_review=False,
                    recommendation="Проверить количество, ставку и итоговую стоимость позиции.",
                    evidence=[item.source],
                ))
        return findings

    def _cross_document(self, documents: list[Document], items: list[CostItem]) -> list[Finding]:
        findings: list[Finding] = []
        calculations = [item for item in items if item.kind == "calculation"]
        for kind in ("financial", "act", "upd"):
            targets = [item for item in items if item.kind == kind and item.verified]
            for target in targets:
                match = self._best_match(target, calculations)
                if not match:
                    continue
                calculation, score = match
                target_rate = target.actual_unit_price
                if target.actual_total is not None and target.actual_quantity:
                    target_rate = target.actual_total / target.actual_quantity
                if target_rate is not None and calculation.unit_price is not None:
                    if abs(target_rate - calculation.unit_price) > 0.02:
                        findings.append(Finding(
                            id=stable_id("rate", target.id, calculation.id),
                            check_id="cross.unit_price", type="cross_document",
                            severity=Severity.HIGH,
                            title=f"Разная ставка: {target.name}",
                            explanation="Ставка в отчётном документе отличается от калькуляции.",
                            expected=money(calculation.unit_price), actual=money(target_rate),
                            confidence=min(0.98, 0.75 + score),
                            recommendation="Проверить версию калькуляции и дополнительные соглашения.",
                            evidence=[calculation.source, target.source],
                        ))
                if target.unit and target.unit not in {"-", "—"} and calculation.unit and self._unit(target.unit) != self._unit(calculation.unit):
                    findings.append(Finding(
                        id=stable_id("unit", target.id, calculation.id),
                        check_id="cross.unit", type="cross_document",
                        severity=Severity.MEDIUM,
                        title=f"Разные единицы измерения: {target.name}",
                        explanation="Единица измерения отличается от калькуляции.",
                        expected=calculation.unit, actual=target.unit,
                        confidence=min(0.95, 0.7 + score),
                        evidence=[calculation.source, target.source],
                    ))
        findings.extend(self._missing_calculation_items(calculations, items))
        findings.extend(self._invoice_act(documents, items))
        return findings

    @staticmethod
    def _unit(value: str) -> str:
        normalized = normalize_text(value).replace("²", "2").replace(" ", "")
        aliases = {
            "кв.м.": "м2", "кв.м": "м2", "м2": "м2", "m2": "м2",
            "квадратныйметр": "м2", "усл.ед": "услуга", "усл.ед.": "услуга",
            "услуга": "услуга", "месяц": "месяц", "мес.": "месяц", "шт.": "шт", "шт": "шт",
        }
        return aliases.get(normalized, normalized)

    @staticmethod
    def _best_match(target: CostItem, calculations: list[CostItem]) -> tuple[CostItem, float] | None:
        if not calculations:
            return None
        if target.line_number:
            normalized = target.line_number.rstrip(".")
            exact = [
                item for item in calculations
                if item.line_number.rstrip(".") == normalized
                and lexical_similarity(target.name, item.name) >= 0.08
            ]
            if exact:
                return exact[0], 1.0
        scored = sorted(
            ((lexical_similarity(target.name, item.name), item) for item in calculations),
            key=lambda pair: pair[0], reverse=True,
        )
        if scored and scored[0][0] >= 0.25:
            return scored[0][1], scored[0][0]
        return None

    @staticmethod
    def _missing_calculation_items(calculations: list[CostItem], items: list[CostItem]) -> list[Finding]:
        findings: list[Finding] = []
        upd_items = [item for item in items if item.kind == "upd"]
        if not upd_items:
            return findings
        for calculation in calculations:
            if RuleEngine._best_match(calculation, upd_items) is None:
                findings.append(Finding(
                    id=stable_id("upd.missing", calculation.id), check_id="cross.upd_missing",
                    type="cross_document", severity=Severity.HIGH,
                    title=f"Позиция калькуляции не найдена в УПД: {calculation.name}",
                    explanation="УПД должен содержать наименования, единицы измерения, количество и суммы по калькуляции.",
                    expected=calculation.name, actual="Отдельная позиция в УПД не найдена",
                    confidence=0.75, recommendation="Проверить детализацию УПД и возможное объединение позиций.",
                    evidence=[calculation.source] + [item.source for item in upd_items[:2]],
                ))
        return findings

    @staticmethod
    def _invoice_act(documents: list[Document], items: list[CostItem]) -> list[Finding]:
        acts = [document for document in documents if document.role == DocumentRole.ACT]
        invoices = [document for document in documents if document.role == DocumentRole.INVOICE]
        if not acts or not invoices:
            return []
        act = acts[0]
        invoice = invoices[0]
        act_text = "\n".join(fragment.text for fragment in act.fragments)
        invoice_text = "\n".join(fragment.text for fragment in invoice.fragments)
        findings: list[Finding] = []
        act_date = document_date(act_text, DocumentRole.ACT)
        invoice_date = document_date(invoice_text, DocumentRole.INVOICE)
        if act_date and invoice_date and invoice_date < act_date:
            findings.append(Finding(
                id=stable_id("invoice.date", act.id, invoice.id), check_id="date.invoice_before_act",
                type="date", severity=Severity.HIGH, title="Счёт выставлен раньше акта",
                explanation="По методическим рекомендациям дата счёта не может предшествовать дате акта.",
                expected=act_date.isoformat(), actual=invoice_date.isoformat(), confidence=0.97,
                evidence=[act.fragments[0].ref(act.name), invoice.fragments[0].ref(invoice.name)],
            ))
        payable_match = re.search(r"5[.]4[.\s\S]{0,700}?(" + MONEY_PATTERN + ")", act_text)
        invoice_amount_match = re.search(r"Всего к оплате[:\s]*(" + MONEY_PATTERN + ")", invoice_text, re.IGNORECASE)
        if payable_match and invoice_amount_match:
            expected = parse_number(payable_match.group(1))
            actual = parse_number(invoice_amount_match.group(1))
            if expected is not None and actual is not None and abs(expected - actual) > 0.02:
                findings.append(Finding(
                    id=stable_id("invoice.amount", act.id, invoice.id), check_id="cross.invoice_amount",
                    type="cross_document", severity=Severity.HIGH,
                    title="Сумма счёта не совпадает с суммой к оплате по акту",
                    explanation="Сумма в счёте отличается от п. 5.4 акта.",
                    expected=money(expected), actual=money(actual), confidence=0.96,
                    evidence=[act.fragments[0].ref(act.name), invoice.fragments[0].ref(invoice.name)],
                ))
        return findings

    def _totals(self, documents: list[Document], items: list[CostItem]) -> list[Finding]:
        findings: list[Finding] = []
        for document in documents:
            total_values: list[float] = []
            total_fragments: list[Fragment] = []
            for fragment in document.fragments:
                if fragment.kind == "image" or not re.search(r"итого|всего к оплате|всего:", normalize_text(fragment.text)):
                    continue
                values = []
                for match in re.findall(MONEY_PATTERN, fragment.text):
                    value = parse_number(match)
                    if value is not None and value >= 100:
                        values.append(value)
                        total_values.append(value)
                if values:
                    total_fragments.append(fragment)
            if not total_values:
                continue
            for kind in {item.kind for item in items if item.source.document_id == document.id and item.verified}:
                document_items = [
                    item for item in items
                    if item.source.document_id == document.id and item.kind == kind and item.verified
                ]
                if kind == "act":
                    continue
                for label, values in (
                    ("плановых", [item.amount for item in document_items if item.amount is not None]),
                    ("фактических", [
                        item.actual_total if item.actual_total is not None else item.actual_amount
                        for item in document_items
                        if item.actual_total is not None or item.actual_amount is not None
                    ]),
                ):
                    if not values:
                        continue
                    calculated = round(sum(values), 2)
                    if not any(abs(calculated - reported) <= 0.02 for reported in total_values):
                        evidence = [fragment.ref(document.name) for fragment in total_fragments[:2]] or [document_items[0].source]
                        findings.append(Finding(
                            id=stable_id("total", document.id, kind, label, calculated),
                            check_id="arithmetic.total", type="arithmetic",
                            severity=Severity.HIGH,
                            title=f"Итоговая сумма не совпадает с суммой {label} позиций",
                            explanation=(
                                f"Сумма извлечённых позиций: {money(calculated)}. "
                                f"В строках итога указаны: {', '.join(money(value) for value in total_values[:8])}."
                            ),
                            expected=money(calculated),
                            actual=", ".join(money(value) for value in total_values[:8]),
                            confidence=0.8,
                            recommendation="Проверить полноту извлечённых строк и итоговую сумму вручную.",
                            evidence=evidence,
                        ))
        return findings

    def _periods(self, documents: list[Document]) -> list[Finding]:
        reports = [document for document in documents if document.role == DocumentRole.CONTENT_REPORT]
        findings: list[Finding] = []
        for report in reports:
            period = self._report_period(report)
            if not period:
                continue
            year, month = period
            for fragment in report.fragments:
                if fragment.kind != "ocr":
                    continue
                for found in parse_dates(fragment.text):
                    if (found.year, found.month) != (year, month):
                        findings.append(Finding(
                            id=stable_id("period.date", fragment.id, found),
                            check_id="date.outside_period", type="date", severity=Severity.HIGH,
                            title="Дата на скане не совпадает с отчётным периодом",
                            explanation=f"Отчётный период: {month:02d}.{year}; на скане обнаружена дата {found.isoformat()}.",
                            expected=f"{month:02d}.{year}", actual=found.isoformat(),
                            confidence=min(0.95, fragment.confidence), evidence=[fragment.ref(report.name)],
                        ))
                for month_name, month_number in MONTHS.items():
                    if month_number != month and re.search(rf"\b{month_name}\b", normalize_text(fragment.text)):
                        findings.append(Finding(
                            id=stable_id("period.month", fragment.id, month_name),
                            check_id="date.month_mismatch", type="date", severity=Severity.MEDIUM,
                            title="Другой месяц на скане отчёта",
                            explanation=f"На скане упоминается «{month_name}», отчётный период — {month:02d}.{year}.",
                            expected=f"{month:02d}.{year}", actual=month_name,
                            confidence=min(0.85, fragment.confidence), evidence=[fragment.ref(report.name)],
                        ))
                for compact_year, compact_month, compact_day in re.findall(r"(?<!\d)(20\d{2})(0[1-9]|1[0-2])([0-2]\d|3[01])(?!\d)(?!:\d{2})", fragment.text):
                    if int(compact_month) != month:
                        compact_date = f"{compact_year}-{compact_month}-{compact_day}"
                        findings.append(Finding(
                            id=stable_id("period.compact", fragment.id, compact_date),
                            check_id="date.compact_period", type="date", severity=Severity.HIGH,
                            title="Дата на скане не совпадает с отчётным периодом",
                            explanation=f"В OCR распознана компактная дата {compact_date}, а отчётный период — {month:02d}.{year}.",
                            expected=f"{month:02d}.{year}", actual=compact_date,
                            confidence=min(0.9, fragment.confidence), evidence=[fragment.ref(report.name)],
                        ))
                for word in re.findall(r"[а-яё]+", normalize_text(fragment.text)):
                    if word in MONTHS:
                        continue
                    close = get_close_matches(word, MONTHS.keys(), n=1, cutoff=0.82)
                    if close and MONTHS[close[0]] != month:
                        findings.append(Finding(
                            id=stable_id("period.fuzzy_month", fragment.id, close[0]),
                            check_id="date.month_mismatch", type="date", severity=Severity.MEDIUM,
                            title="Другой месяц на скане отчёта",
                            explanation=f"OCR «{word}» сопоставлено с «{close[0]}», отчётный период — {month:02d}.{year}.",
                            expected=f"{month:02d}.{year}", actual=f"{word} → {close[0]}",
                            confidence=min(0.8, fragment.confidence), evidence=[fragment.ref(report.name)],
                        ))
                for hours, minutes in re.findall(r"\b(\d{1,2}):(\d{2,3})\b", fragment.text):
                    if int(minutes) > 59:
                        findings.append(Finding(
                            id=stable_id("time.invalid", fragment.id, hours, minutes),
                            check_id="time.invalid", type="format", severity=Severity.MEDIUM,
                            title="Некорректное время на скане",
                            explanation=f"Значение {hours}:{minutes} не является корректным временем.",
                            expected="Минуты от 00 до 59", actual=f"{hours}:{minutes}",
                            confidence=min(0.98, fragment.confidence), evidence=[fragment.ref(report.name)],
                        ))
        return findings

    @staticmethod
    def _report_period(document: Document) -> tuple[int, int] | None:
        text = normalize_text(" ".join(fragment.text for fragment in document.fragments[:30]))
        match = re.search(r"за\s+(" + "|".join(MONTHS) + r")\s+(\d{4})", text)
        if match:
            return int(match.group(2)), MONTHS[match.group(1)]
        dates = parse_dates(text)
        if len(dates) >= 2 and dates[0].year == dates[1].year and dates[0].month == dates[1].month:
            return dates[0].year, dates[0].month
        return None

    def _special_rules(self, documents: list[Document]) -> list[Finding]:
        findings: list[Finding] = []
        contracts = [document for document in documents if document.role == DocumentRole.CONTRACT]
        financials = [document for document in documents if document.role == DocumentRole.FINANCIAL_REPORT]
        if contracts and financials:
            contract_text = normalize_text(" ".join(f.text for f in contracts[0].fragments[:150]))
            profit_reported: set[str] = set()
            for report in financials:
                for fragment in report.fragments:
                    if "прибыль" in normalize_text(fragment.text) and "прибыль" not in contract_text and report.id not in profit_reported:
                        profit_reported.add(report.id)
                        findings.append(Finding(
                            id=stable_id("profit", fragment.id), check_id="contract.unallowed_profit",
                            type="contract", severity=Severity.HIGH,
                            title="В расчёте указана прибыль, не предусмотренная договором",
                            explanation="В финансовом отчёте есть прибыль, а условия договора её не предусматривают.",
                            expected="Затраты в пределах цены договора", actual=fragment.text[:400],
                            confidence=0.9, evidence=[fragment.ref(report.name)],
                        ))
                text = normalize_text(" ".join(fragment.text for fragment in report.fragments))
                if "cny" in text and "курс" not in text:
                    findings.append(Finding(
                        id=stable_id("currency.rate", report.id), check_id="currency.missing_rate",
                        type="primary_document", severity=Severity.HIGH,
                        title="Не указан курс пересчёта валюты в рубли",
                        explanation="В финансовом отчёте есть суммы CNY, но не найден курс пересчёта.",
                        expected="Курс CNY/RUB и дата пересчёта", actual="Курс не найден",
                        confidence=0.8, evidence=[report.fragments[0].ref(report.name)],
                    ))
        return findings

    @staticmethod
    def _image_duplicates(documents: list[Document]) -> list[Finding]:
        records: list[tuple[str, str, str, Fragment]] = []
        for document in documents:
            if document.role != DocumentRole.CONTENT_REPORT:
                continue
            for fragment in document.fragments:
                if fragment.kind != "image" or not fragment.image_path:
                    continue
                path = Path(fragment.image_path)
                if not path.exists():
                    continue
                try:
                    with Image.open(path) as image:
                        if image.width < 150 or image.height < 150:
                            continue
                        phash = str(imagehash.phash(image.convert("RGB")))
                    records.append((hashlib.sha256(path.read_bytes()).hexdigest(), phash, document.name, fragment))
                except Exception:
                    continue
        findings: list[Finding] = []
        exact_groups: dict[str, list[tuple[str, str, str, Fragment]]] = defaultdict(list)
        for record in records:
            exact_groups[record[0]].append(record)
        for digest, group in exact_groups.items():
            if len(group) < 2:
                continue
            findings.append(Finding(
                id=stable_id("image.exact", digest), check_id="image.exact_duplicate",
                type="image_duplicate", severity=Severity.HIGH,
                title="Одно изображение использовано несколько раз",
                explanation=f"Найдено {len(group)} байт-в-байт одинаковых файла изображения.",
                expected="Уникальные подтверждающие материалы",
                actual=f"SHA-256: {digest[:16]}…", confidence=0.99,
                recommendation="Проверить, не подтверждает ли один файл разные работы или расходы.",
                evidence=[fragment.ref(name) for _, _, name, fragment in group[:6]],
            ))

        parent = list(range(len(records)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(left: int, right: int) -> None:
            left_root, right_root = find(left), find(right)
            if left_root != right_root:
                parent[right_root] = left_root

        for index, (_, left_hash, _, left) in enumerate(records):
            for other_index, (_, right_hash, _, right) in enumerate(records[index + 1:], index + 1):
                if left.document_id == right.document_id and left.page == right.page:
                    continue
                if imagehash.hex_to_hash(left_hash) - imagehash.hex_to_hash(right_hash) <= 2:
                    union(index, other_index)
        clusters: dict[int, list[tuple[str, str, str, Fragment]]] = defaultdict(list)
        for index, record in enumerate(records):
            clusters[find(index)].append(record)
        for cluster in clusters.values():
            if len(cluster) < 2:
                continue
            digest = stable_id("image.cluster", *(record[3].id for record in cluster))
            findings.append(Finding(
                id=digest, check_id="image.near_duplicate", type="image_duplicate",
                severity=Severity.LOW,
                title="Серия похожих изображений — проверить повторное использование",
                explanation=(
                    f"pHash объединил {len(cluster)} изображений. Мелкий текст и детали могут отличаться, "
                    "поэтому это кандидат на ручную проверку, а не доказательство дубля."
                ),
                expected="Проверка назначения каждого подтверждения",
                actual=f"Похожих изображений в серии: {len(cluster)}", confidence=0.5,
                recommendation="Сравнить изображения и подписи к ним вручную; не считать совпадение доказанным автоматически.",
                evidence=[fragment.ref(name) for _, _, name, fragment in cluster[:6]],
            ))
        return findings[:15]

    @staticmethod
    def _deduplicate(findings: list[Finding]) -> list[Finding]:
        unique: dict[str, Finding] = {}
        for finding in findings:
            unique.setdefault(finding.id, finding)
        return list(unique.values())
