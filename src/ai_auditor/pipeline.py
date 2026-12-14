from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .config import Settings
from .ingest import DocumentIngestor
from .models import AuditResult, DocumentRole
from .primary_docs import PrimaryDocumentAuditor
from .qwen import QwenClient
from .reporting import ExplanationGenerator, ReportWriter, SEVERITY_ORDER
from .rules import RuleEngine
from .semantic import CostExtractor, SemanticAuditor, StructureExtractor
from .tables import DeterministicTables, verify_items
from .vision import VisionAuditor

Progress = Callable[[str, float], None]


class AuditPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def run(self, source: Path, run_dir: Path, progress: Progress | None = None) -> tuple[AuditResult, dict[str, Path]]:
        progress = progress or (lambda _stage, _value: None)
        run_dir.mkdir(parents=True, exist_ok=True)
        qwen = QwenClient(self.settings, run_dir / "qwen_cache")
        progress("Проверка локальной Qwen", 0.02)
        qwen.preflight()

        progress("Извлечение документов и OCR", 0.08)
        ingestor = DocumentIngestor(self.settings, run_dir)
        documents = ingestor.ingest_all(source)
        if not documents:
            raise ValueError("В выбранном комплекте нет PDF, DOCX, XLSX или изображений")

        progress("Структурирование требований", 0.25)
        structure = StructureExtractor(qwen, self.settings.max_requirements)
        requirements = []
        for contract in [document for document in documents if document.role == DocumentRole.CONTRACT]:
            requirements.extend(structure.requirements(contract))

        progress("Извлечение позиций затрат", 0.42)
        cost_extractor = CostExtractor(qwen)
        primary = PrimaryDocumentAuditor(documents)
        cost_items = DeterministicTables().extract(documents) + primary.cost_items() + verify_items(cost_extractor.extract(documents))

        progress("Сопоставление требований с отчётами", 0.58)
        semantic = SemanticAuditor(qwen)
        semantic_findings = semantic.audit(
            requirements,
            [document for document in documents if document.role == DocumentRole.CONTENT_REPORT],
        )

        progress("Арифметика, реквизиты, даты и дубли", 0.76)
        rule_findings = RuleEngine(primary).audit(documents, cost_items)

        progress("Проверка изображений через Qwen-VL", 0.83)
        vision = VisionAuditor(qwen, self.settings.max_vision_images)
        vision_findings = []
        if self.settings.enable_vision:
            vision_findings = vision.audit(
                requirements,
                [document for document in documents if document.role == DocumentRole.CONTENT_REPORT],
            )

        progress("Формирование объяснений и отчёта", 0.9)
        explanation = ExplanationGenerator(qwen)
        findings = semantic_findings + rule_findings + vision_findings
        explanation.explain(findings)
        findings.sort(key=lambda finding: SEVERITY_ORDER[finding.severity])
        warnings = (
            structure.warnings + cost_extractor.warnings + semantic.warnings + explanation.warnings
            + vision.warnings
            + [warning for document in documents for warning in document.metadata.get("warnings", [])]
        )
        unverified = sum(not item.verified for item in cost_items)
        if unverified:
            warnings.append(
                f"Числовые значения, не подтверждённые источником, исключены из проверок: {unverified}. "
                "Соответствующие позиции требуют ручного просмотра."
            )
        result = AuditResult(
            model=self.settings.model,
            documents=documents,
            requirements=requirements,
            cost_items=cost_items,
            findings=findings,
            metadata={
                "source": str(source),
                "warnings": warnings,
                "offline": True,
                "coverage": {
                    "requirements": len(requirements),
                    "cost_items": len(cost_items),
                    "semantic_findings": len(semantic_findings),
                    "rule_findings": len(rule_findings),
                    "vision_findings": len(vision_findings),
                    "unverified_cost_items": unverified,
                },
            },
        )
        paths = ReportWriter(run_dir).write(result)
        progress("Готово", 1.0)
        return result, paths
