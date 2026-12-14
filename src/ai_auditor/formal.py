from __future__ import annotations

import re

from .models import CostItem, Document, DocumentRole, Finding, Severity, SourceRef, stable_id
from .primary_docs import PrimaryDocumentAuditor, flat_text
from .text import normalize_text, parse_dates


class FormalAuditor:
    def __init__(self, documents: list[Document], items: list[CostItem], primary: PrimaryDocumentAuditor) -> None:
        self.documents = documents
        self.items = items
        self.primary = primary

    def audit(self) -> list[Finding]:
        findings: list[Finding] = []
        findings.extend(self._titles())
        findings.extend(self._act_form())
        findings.extend(self._content_numbering())
        findings.extend(self._timesheet_number())
        findings.extend(self._mailing_quantity())
        findings.extend(self._event_dates())
        findings.extend(self._calculation_structure())
        return findings

    @staticmethod
    def _text(document: Document, page: int | None = None) -> str:
        return flat_text("\n".join(
            fragment.text for fragment in document.fragments
            if fragment.kind != "image" and (page is None or fragment.page == page)
        ))

    @staticmethod
    def _source(document: Document, page: int | None = None) -> SourceRef:
        fragments = [
            fragment for fragment in document.fragments
            if fragment.kind != "image" and (page is None or fragment.page == page)
        ]
        fragment = max(fragments, key=lambda item: len(item.text), default=document.fragments[0])
        return fragment.ref(document.name, quote_limit=5000)

    @staticmethod
    def finding(check_id: str, title: str, explanation: str, expected: str, actual: str,
                evidence: list[SourceRef], severity: Severity = Severity.MEDIUM) -> Finding:
        return Finding(
            id=stable_id(check_id, *(ref.fragment_id for ref in evidence), expected, actual),
            check_id=check_id,
            type="format" if check_id.startswith("format.") else "cross_document",
            severity=severity,
            title=title,
            explanation=explanation,
            expected=expected,
            actual=actual,
            confidence=0.95,
            manual_review=False,
            evidence=evidence,
        )

    def _titles(self) -> list[Finding]:
        findings = []
        for document in self.documents:
            if document.role not in {DocumentRole.CONTENT_REPORT, DocumentRole.FINANCIAL_REPORT}:
                continue
            text = normalize_text(self._text(document, 1))
            required = ("согласовано", "утверждаю") if document.role == DocumentRole.CONTENT_REPORT else ("утверждаю",)
            missing = [value for value in required if value not in text]
            if missing:
                check_id = "format.content_title" if document.role == DocumentRole.CONTENT_REPORT else "format.financial_title"
                findings.append(self.finding(
                    check_id, "Титульный лист не содержит обязательных реквизитов согласования",
                    "На первой странице отчёта не найдены предусмотренные регламентом блоки согласования или утверждения.",
                    ", ".join(value.upper() for value in required), "Отсутствует: " + ", ".join(value.upper() for value in missing),
                    [self._source(document, 1)],
                ))
        return findings

    def _act_form(self) -> list[Finding]:
        findings = []
        contracts = [document for document in self.documents if document.role == DocumentRole.CONTRACT]
        contract_text = normalize_text(" ".join(self._text(document) for document in contracts))
        for document in self.documents:
            if document.role != DocumentRole.ACT:
                continue
            first_page = self._text(document, 1).lower().replace("ё", "е")
            if re.match(r"приложение\s*№\s*4\b", first_page):
                findings.append(self.finding(
                    "format.act_attachment", "В шапке акта указано лишнее Приложение № 4",
                    "Акт оформлен как приложение к договору, хотя в комплекте он является самостоятельным документом приёмки.",
                    "Акт сдачи-приёмки без обозначения Приложения № 4", "Приложение № 4",
                    [self._source(document, 1)],
                ))
            if "оказание услуг по" in contract_text and "оказание услуги по" in first_page:
                findings.append(self.finding(
                    "format.act_service_wording", "Наименование услуги в акте не совпадает с договором",
                    "В акте использована форма единственного числа «Оказание услуги», тогда как в договоре указано «оказание услуг».",
                    "Оказание услуг", "Оказание услуги", [self._source(document, 1)],
                ))
        return findings

    def _content_numbering(self) -> list[Finding]:
        contracts = [document for document in self.documents if document.role == DocumentRole.CONTRACT]
        reports = [document for document in self.documents if document.role == DocumentRole.CONTENT_REPORT]
        if not contracts or not reports:
            return []
        contract_text = self._text(contracts[0])
        section_match = re.search(r"\b4[.]\s*Состав\s+Услуг", contract_text, re.IGNORECASE)
        if not section_match:
            return []
        technical_text = contract_text[section_match.end():].split("Приложение № 2", 1)[0]
        expected = list(dict.fromkeys(re.findall(r"(?<![\d.])(4[.][1-9]\d*)[.]\s", technical_text)))[:20]
        if len(expected) < 3:
            return []
        findings = []
        for report in reports:
            text = self._text(report)
            missing = [clause for clause in expected if not re.search(rf"(?<![\d.]){re.escape(clause)}(?![\d])", text)]
            if len(missing) >= max(2, len(expected) // 2):
                headings = re.findall(r"(?m)^\s*(\d+)[.]?\s+([A-ZА-ЯЁ][^\n]{3,100})", "\n".join(fragment.text for fragment in report.fragments[:25]))[:6]
                findings.append(self.finding(
                    "format.content_numbering", "Содержание не повторяет нумерацию и последовательность ТЗ",
                    "Регламент требует повторять пункты Технического задания, а в отчёте использована самостоятельная нумерация разделов.",
                    ", ".join(expected), "Отсутствуют пункты: " + ", ".join(missing) + ("; разделы отчёта: " + ", ".join(item[0] for item in headings) if headings else ""),
                    [self._source(contracts[0]), self._source(report, 2)],
                ))
        return findings

    def _timesheet_number(self) -> list[Finding]:
        findings = []
        pattern = r"\d{2,}[A-ZА-ЯЁ]{1,4}\s*-\s*\d{3,}"

        def canonical(value: str) -> str:
            value = re.sub(r"\s+", "", value)
            return re.sub(r"3(?=К)", "З", value.upper().replace("K", "К"))

        for row in self.primary.rows:
            if "табель" not in normalize_text(row.references):
                continue
            reference_text = flat_text(row.references + " " + " ".join(
                fragment.text for fragment in row.document.fragments
                if fragment.page == row.fragment.page and fragment.kind in {"text", "ocr"}
            ))
            expected = list(dict.fromkeys(canonical(value) for value in re.findall(pattern, reference_text)))
            if not expected:
                continue
            actual_pages = [page for page in self.primary.pages if "табель" in normalize_text(page.text) and page.page != row.fragment.page]
            actual = list(dict.fromkeys(canonical(value) for page in actual_pages for value in re.findall(pattern, page.normalized)))
            if actual and not set(expected).intersection(actual):
                findings.append(self.finding(
                    "primary.timesheet_number", "Номер табеля не совпадает с реквизитами финансовой таблицы",
                    "Номер документа в приложенном табеле отличается от номера, указанного в строке затрат.",
                    ", ".join(expected), ", ".join(actual),
                    [row.source] + [page.ref("ТАБЕЛЬ") for page in actual_pages[:1]],
                ))
        return findings

    def _mailing_quantity(self) -> list[Finding]:
        findings = []
        reports = [document for document in self.documents if document.role == DocumentRole.CONTENT_REPORT]
        for report in reports:
            for fragment in report.fragments:
                if fragment.kind == "image":
                    continue
                match = re.search(r"осуществлено\s+(\d+)\s+рассылок", normalize_text(fragment.text))
                if not match:
                    continue
                reported = int(match.group(1))
                financial = next((row for row in self.primary.rows if re.search(r"\b[SML]\s+письм", row.name, re.IGNORECASE)), None)
                act = next((row for row in self.primary.acts if row.actual_quantity > 0 and re.search(r"\b[SML]\s+письм", row.name, re.IGNORECASE)), None)
                if financial and act and reported != int(financial.quantity):
                    findings.append(self.finding(
                        "content.mailing_quantity", "Количество рассылок различается в отчёте и финансовых документах",
                        "В содержательном отчёте заявлено иное количество писем, чем принято в финансовой таблице; количество в акте также требует корректировки.",
                        f"{financial.quantity} по финансовой таблице", f"{reported} в содержательном отчёте; {act.actual_quantity} в акте",
                        [fragment.ref(report.name), financial.source, act.source], Severity.HIGH,
                    ))
        return findings

    def _event_dates(self) -> list[Finding]:
        contracts = [document for document in self.documents if document.role == DocumentRole.CONTRACT]
        if not contracts:
            return []
        text = self._text(contracts[0])
        match = re.search(r"Сроки\s+проведения\s+Выставки\s*:(.{50,1800}?)(?=\b1[.]6[.]|\b2[.]\s|$)", text, re.IGNORECASE)
        if not match:
            return []
        dates = parse_dates(match.group(1))
        if not dates:
            return []
        event_year = max({value.year for value in dates}, key=lambda year: sum(value.year == year for value in dates))
        dates = [value for value in dates if value.year == event_year]
        if not dates:
            return []
        start, end = min(dates), max(dates)
        findings = []
        for report in self.documents:
            if report.role != DocumentRole.CONTENT_REPORT:
                continue
            for fragment in report.fragments:
                if fragment.kind not in {"text", "ocr"}:
                    continue
                if len(fragment.text) > 250 or not re.search(r"(?<![\d.])\d{1,2}[.:]\d{2}(?![\d.])", fragment.text):
                    continue
                for found in parse_dates(fragment.text):
                    if found < start or found > end:
                        findings.append(self.finding(
                            "date.service_period", "Дата на подтверждающем материале вне срока оказания услуги",
                            "Дата на фотографии не входит в период монтажа, проведения и демонтажа мероприятия из Технического задания.",
                            f"{start.isoformat()} — {end.isoformat()}", found.isoformat(),
                            [self._source(contracts[0]), fragment.ref(report.name)], Severity.HIGH,
                        ))
        return findings

    def _calculation_structure(self) -> list[Finding]:
        calculations = [item for item in self.items if item.kind == "calculation"]
        if len(calculations) < 2:
            return []
        findings = []
        for document in self.documents:
            if document.role != DocumentRole.FINANCIAL_REPORT:
                continue
            for fragment in document.fragments:
                if fragment.kind != "table" or "фактическ" not in normalize_text(fragment.text):
                    continue
                if not re.search(r"\d+[.]\s*\d+(?:[.]\d+)?\s*[-–—]\s*\d+(?:[.]\d+)?", fragment.text):
                    continue
                expected = ", ".join(f"{item.line_number} {item.name}" for item in calculations[:8])
                source = fragment.ref(document.name, quote_limit=12000)
                evidence = [item.source for item in calculations[:5]] + [source]
                findings.append(self.finding(
                    "financial.calculation_structure", "Финансовая таблица объединяет позиции вместо последовательности калькуляции",
                    "Строки затрат должны повторять порядок и детализацию калькуляции, а не объединять несколько пунктов в одну услугу.",
                    expected, "Одна объединённая позиция вместо отдельных строк калькуляции", evidence, Severity.HIGH,
                ))
                findings.append(self.finding(
                    "financial.calculation_values", "Невозможно сопоставить единицы, стоимость и страницы с калькуляцией",
                    "Объединённая строка не повторяет единицы измерения, количество и построчные ссылки на первичные документы по позициям калькуляции.",
                    "Отдельные единицы, количество, суммы и страницы для каждой позиции", "Сводная услуга «мероприятие» и общий диапазон страниц",
                    evidence, Severity.HIGH,
                ))
        return findings
