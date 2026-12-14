from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .models import (
    CostItem, Document, DocumentRole, Finding, Fragment, Requirement,
    Severity, SourceRef, stable_id,
)
from .qwen import QwenClient, QwenError
from .text import lexical_similarity, normalize_text, parse_number

CLAUSE_RE = re.compile(r"^\s*((?:\d+\.){2,7})\s*(.*)$")


class StructureExtractor:
    def __init__(self, qwen: QwenClient, max_requirements: int = 0) -> None:
        self.qwen = qwen
        self.max_requirements = max_requirements
        self.warnings: list[str] = []

    def requirements(self, contract: Document) -> list[Requirement]:
        raw = self._clauses(contract)
        if self.max_requirements > 0:
            raw = raw[:self.max_requirements]
        requirements: list[Requirement] = []
        for clause, text, fragment in raw:
            requirement = Requirement(
                id=stable_id(contract.id, clause, text[:100]),
                clause=clause,
                title=text.split("\n", 1)[0][:300],
                text=text,
                source=fragment.ref(contract.name),
            )
            if len(text) > 50:
                try:
                    structured = self.qwen.generate_json(
                        self._requirement_prompt(requirement, contract.name),
                        self._requirement_schema(),
                        max_tokens=700,
                    )
                    requirement.title = str(structured.get("title") or requirement.title)[:300]
                    requirement.category = str(structured.get("category") or "")[:100]
                    requirement.conditions = [
                        str(condition)[:500] for condition in structured.get("conditions", [])
                        if str(condition).strip()
                    ][:12] if isinstance(structured.get("conditions"), list) else []
                except QwenError as exc:
                    self.warnings.append(f"Структурирование {clause}: {exc}")
            requirements.append(requirement)
        return requirements

    @staticmethod
    def _clauses(contract: Document) -> list[tuple[str, str, Fragment]]:
        fragments = sorted(
            (fragment for fragment in contract.fragments if fragment.kind in {"text", "ocr"} and fragment.text.strip()),
            key=lambda item: (item.page, item.bbox[1] if item.bbox else 0, item.bbox[0] if item.bbox else 0),
        )
        started = False
        finished = False
        current_clause = ""
        current_lines: list[str] = []
        current_fragment: Fragment | None = None
        result: list[tuple[str, str, Fragment]] = []

        def flush() -> None:
            nonlocal current_clause, current_lines, current_fragment
            if current_clause and current_fragment and len("\n".join(current_lines)) > 35:
                result.append((current_clause, "\n".join(current_lines).strip(), current_fragment))
            current_clause, current_lines, current_fragment = "", [], None

        for fragment in fragments:
            for line in fragment.text.splitlines():
                stripped = line.strip()
                normalized = normalize_text(stripped)
                if "техническое задание" in normalized and len(stripped) < 150:
                    started = True
                    continue
                if started and (
                    re.fullmatch(r"приложение\s*№\s*2", normalized)
                    or re.search(r"приложение\s*№\s*2\s+к\s+договору", normalized)
                    or re.fullmatch(r"калькуляция", normalized)
                ):
                    finished = True
                if finished or not started:
                    continue
                match = CLAUSE_RE.match(stripped)
                if match:
                    flush()
                    current_clause = match.group(1).rstrip(".")
                    current_lines = [match.group(2) or stripped]
                    current_fragment = fragment
                elif current_clause:
                    current_lines.append(stripped)
        flush()
        if result:
            return result
        return self._fallback_clauses(fragments)

    @staticmethod
    def _fallback_clauses(fragments: list[Fragment]) -> list[tuple[str, str, Fragment]]:
        result = []
        for index, fragment in enumerate(fragments):
            if len(fragment.text) > 80:
                result.append((f"Фрагмент {index + 1}", fragment.text, fragment))
        return result

    @staticmethod
    def _requirement_prompt(requirement: Requirement, document_name: str) -> str:
        return (
            f"Документ: {document_name}. Пункт: {requirement.clause}.\n"
            "Структурируй только смысл пункта ТЗ. title — краткое наименование; "
            "category — тип работ; conditions — атомарные проверяемые условия, включая числа, сроки "
            "и требуемые подтверждения. Не добавляй условия, которых нет в тексте.\n\n"
            f"Текст пункта:\n{requirement.text[:6500]}"
        )

    @staticmethod
    def _requirement_schema() -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "category": {"type": "string"},
                "conditions": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["title", "category", "conditions"],
        }


class CostExtractor:
    def __init__(self, qwen: QwenClient) -> None:
        self.qwen = qwen
        self.warnings: list[str] = []

    def extract(self, documents: list[Document]) -> list[CostItem]:
        items: list[CostItem] = []
        for document in documents:
            kind = self._kind(document.role)
            if not kind:
                continue
            for page, fragments in self._candidate_pages(document).items():
                try:
                    payload = self.qwen.generate_json(
                        self._prompt(document, page, fragments, kind),
                        self._schema(kind),
                        max_tokens=3500,
                    )
                    items.extend(self._items(document, page, fragments, payload, kind))
                except QwenError as exc:
                    self.warnings.append(f"Таблица {document.name}, стр. {page}: {exc}")
        unique: dict[tuple[object, ...], CostItem] = {}
        for item in items:
            key = (
                item.source.document_id, item.kind, normalize_text(item.line_number),
                normalize_text(item.name), item.quantity, item.unit_price, item.amount,
                item.actual_quantity, item.actual_unit_price, item.actual_amount, item.actual_total,
            )
            unique.setdefault(key, item)
        return list(unique.values())

    @staticmethod
    def _kind(role: DocumentRole) -> str | None:
        return {
            DocumentRole.FINANCIAL_REPORT: "financial",
            DocumentRole.ACT: "act",
            DocumentRole.INVOICE: "invoice",
        }.get(role)

    @staticmethod
    def _candidate_pages(document: Document) -> dict[int, list[Fragment]]:
        grouped: dict[int, list[Fragment]] = defaultdict(list)
        for fragment in document.fragments:
            if fragment.kind != "image" and fragment.text.strip():
                grouped[fragment.page].append(fragment)
        candidates: dict[int, list[Fragment]] = {}
        calculation_started = document.role != DocumentRole.CONTRACT
        for page, fragments in sorted(grouped.items()):
            text = "\n".join(fragment.text for fragment in fragments)
            normalized = normalize_text(text)
            if document.role == DocumentRole.CONTRACT:
                if re.search(r"калькуляция", normalized) and len(re.findall(r"\d+[ ,.]\d{2}", text)) >= 2:
                    calculation_started = True
                if re.search(r"приложение\s*№\s*3", normalized):
                    calculation_started = False
            money_count = len(re.findall(r"\d[\d\s]*[ ,.]\d{2}", text))
            keywords = ("стоимость" in normalized or "к оплате" in normalized or "итого" in normalized)
            if calculation_started and money_count >= 2 and keywords:
                if document.role == DocumentRole.FINANCIAL_REPORT:
                    is_main_table = "калькуляц" in normalized and ("фактическ" in normalized or "затрат" in normalized)
                    if is_main_table:
                        candidates[page] = fragments
                elif document.role == DocumentRole.ACT:
                    if "предусмотрено" in normalized and "фактически" in normalized:
                        candidates[page] = fragments
                else:
                    candidates[page] = fragments
        return candidates

    @staticmethod
    def _prompt(document: Document, page: int, fragments: list[Fragment], kind: str) -> str:
        body = "\n\n".join(f"[{fragment.id}]\n{fragment.text}" for fragment in fragments)
        return (
            f"Извлеки позиции таблицы из документа {document.name}, страница {page}. "
            f"Тип таблицы: {kind}. Сохрани номер пункта, наименование, единицы измерения и все "
            "плановые и фактические числа. Не вычисляй значения самостоятельно, не исправляй ошибки "
            "документа. Суммы возвращай СТРОКАМИ с точкой вместо десятичной запятой, без изменения "
            "числового значения: `62 664,00` = `62664.00`, а не `6266400`. "
            "Не масштабируй и не округляй значения: 126 = 126, а не 0.126; 42 = 42; 84 = 84; 20 = 20; 1 = 1. "
            "actual_amount — стоимость без НДС, actual_total — стоимость с НДС, vat_amount — сам НДС. "
            "Для УПД сохраняй соответствие колонок: `9 724\n645.71` = 9724645.71; "
            "`486\n232.29` = 486232.29; `10 210\n878.00` = 10210878.00. "
            "Для каждой позиции укажи ID одного "
            "переданного фрагмента-источника. Не включай строку ИТОГО как обычную позицию.\n\n"
            f"Фрагменты:\n{body[:9000]}"
        )

    @staticmethod
    def _schema(kind: str) -> dict[str, Any]:
        number = {"type": ["string", "null"]}
        item: dict[str, Any] = {
            "line_number": {"type": "string"},
            "name": {"type": "string"},
            "unit": {"type": "string"},
            "source_fragment_id": {"type": "string"},
        }
        required = ["line_number", "name", "unit", "source_fragment_id"]
        if kind in {"calculation", "financial", "act"}:
            item.update({"quantity": number, "unit_price": number, "amount": number})
            required.extend(["quantity", "unit_price", "amount"])
        if kind in {"financial", "act"}:
            item.update({"actual_quantity": number, "actual_unit_price": number, "actual_amount": number})
            required.extend(["actual_quantity", "actual_unit_price", "actual_amount"])
        if kind in {"upd", "invoice"}:
            item.update({
                "actual_quantity": number,
                "actual_unit_price": number,
                "actual_amount": number,
                "actual_total": number,
                "vat_amount": number,
            })
            required.extend(["actual_quantity", "actual_unit_price", "actual_amount", "actual_total", "vat_amount"])
        return {
            "type": "object",
            "properties": {"items": {"type": "array", "items": {"type": "object", "properties": item, "required": required}}},
            "required": ["items"],
        }

    @staticmethod
    def _items(
        document: Document,
        page: int,
        fragments: list[Fragment],
        payload: dict[str, Any],
        kind: str,
    ) -> list[CostItem]:
        fragment_map = {fragment.id: fragment for fragment in fragments}
        result: list[CostItem] = []
        raw_items = payload.get("items", [])
        if not isinstance(raw_items, list):
            return result
        for index, item in enumerate(raw_items):
            name = str(item.get("name", "")).strip()
            if not name or normalize_text(name) in {"итого", "всего", "всего к оплате"}:
                continue
            source_fragment = fragment_map.get(item.get("source_fragment_id"), fragments[0])
            result.append(CostItem(
                id=stable_id(document.id, page, kind, index, name),
                line_number=str(item.get("line_number", "")),
                name=name,
                kind=kind,
                unit=str(item.get("unit", "")),
                quantity=parse_number(item.get("quantity")),
                unit_price=parse_number(item.get("unit_price")),
                amount=parse_number(item.get("amount")),
                actual_quantity=parse_number(item.get("actual_quantity")),
                actual_unit_price=parse_number(item.get("actual_unit_price")),
                actual_amount=parse_number(item.get("actual_amount")),
                actual_total=parse_number(item.get("actual_total")),
                vat_amount=parse_number(item.get("vat_amount")),
                source=source_fragment.ref(document.name, quote_limit=16000),
            ))
        return result


class SemanticAuditor:
    def __init__(self, qwen: QwenClient) -> None:
        self.qwen = qwen
        self.warnings: list[str] = []

    def audit(self, requirements: list[Requirement], reports: list[Document]) -> list[Finding]:
        if not reports:
            return []
        findings: list[Finding] = []
        for requirement in requirements:
            if self._informational(requirement):
                continue
            candidates = self._candidates(requirement, reports)
            try:
                response = self.qwen.generate_json(
                    self._prompt(requirement, candidates),
                    self._schema(),
                    thinking=False,
                    max_tokens=1100,
                )
                finding = self._finding(requirement, candidates, response, {
                    report.id: report.name for report in reports
                })
                if finding:
                    findings.append(finding)
            except QwenError as exc:
                self.warnings.append(f"Сопоставление {requirement.clause}: {exc}")
        return findings

    @staticmethod
    def _informational(requirement: Requirement) -> bool:
        title = normalize_text(requirement.title + " " + requirement.text[:300])
        markers = (
            "объект закупки", "место оказания", "общая информация", "термины и определения",
            "краткое описание", "объем оказания", "объем услуг", "срок оказания",
        )
        return any(marker in title for marker in markers)

    @staticmethod
    def _candidates(requirement: Requirement, reports: list[Document]) -> list[Fragment]:
        scored: list[tuple[float, Fragment]] = []
        for report in reports:
            for fragment in report.fragments:
                if fragment.kind == "image" or len(fragment.text) < 25:
                    continue
                score = lexical_similarity(requirement.text, fragment.text)
                if normalize_text(requirement.clause) in normalize_text(fragment.text):
                    score += 0.25
                scored.append((score, fragment))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        selected = scored[:6]
        return [fragment for _, fragment in selected]

    @staticmethod
    def _prompt(requirement: Requirement, candidates: list[Fragment]) -> str:
        body = "\n\n".join(
            f"[{fragment.id}] документ={fragment.document_id}, страница={fragment.page}\n{fragment.text[:2200]}"
            for fragment in candidates
        )
        conditions = "\n".join(f"- {condition}" for condition in requirement.conditions) or requirement.text
        return (
            f"Проверь пункт ТЗ {requirement.clause}: {requirement.title}.\n"
            f"Условия:\n{conditions}\n\n"
            "Определи, подтверждают ли фрагменты отчёта выполнение именно этих условий. "
            "supported — все условия раскрыты; partial — раскрыта только часть; missing — выполнение "
            "не описано; contradiction — есть фактическое противоречие; insufficient — фрагменты "
            "не позволяют решить. Не считай пересказ ТЗ доказательством сам по себе. Верни только "
            "ID переданных фрагментов, на которые опирается вывод.\n\n"
            f"Фрагменты отчёта:\n{body[:14000]}"
        )

    @staticmethod
    def _schema() -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["supported", "partial", "missing", "contradiction", "insufficient"]},
                "explanation": {"type": "string"},
                "evidence_fragment_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["status", "explanation", "evidence_fragment_ids"],
        }

    @staticmethod
    def _finding(
        requirement: Requirement,
        candidates: list[Fragment],
        response: dict[str, Any],
        document_names: dict[str, str],
    ) -> Finding | None:
        status = response.get("status", "insufficient")
        if status == "supported":
            return None
        candidate_map = {fragment.id: fragment for fragment in candidates}
        evidence = [
            candidate_map[fragment_id].ref(document_names[candidate_map[fragment_id].document_id])
            for fragment_id in response.get("evidence_fragment_ids", [])
            if fragment_id in candidate_map
        ]
        if not evidence and candidates:
            evidence = [candidates[0].ref(document_names[candidates[0].document_id])]
        evidence.insert(0, requirement.source)
        titles = {
            "partial": "Требование раскрыто частично",
            "missing": "Требование не подтверждено в отчёте",
            "contradiction": "Содержательное противоречие",
            "insufficient": "Недостаточно данных для подтверждения",
        }
        severities = {
            "partial": Severity.MEDIUM,
            "missing": Severity.HIGH,
            "contradiction": Severity.HIGH,
            "insufficient": Severity.LOW,
        }
        return Finding(
            id=stable_id("semantic", requirement.id, status),
            check_id=f"semantic.{status}",
            type="semantic_coverage",
            severity=severities[status],
            title=f"{titles[status]}: {requirement.clause}",
            explanation=str(response.get("explanation") or titles[status]),
            expected=requirement.text[:800],
            actual=evidence[1].quote[:800] if len(evidence) > 1 else "Подтверждающий фрагмент не найден",
            confidence=0.65 if len(evidence) > 1 else 0.45,
            manual_review=True,
            recommendation="Сопоставить пункт ТЗ с отчётом и приложенными подтверждениями вручную.",
            evidence=evidence,
        )
