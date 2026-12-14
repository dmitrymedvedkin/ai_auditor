from __future__ import annotations

from pathlib import Path
from typing import Any

from .models import Document, DocumentRole, Finding, Fragment, Requirement, Severity
from .qwen import QwenClient, QwenError
from .text import lexical_similarity


class VisionAuditor:
    def __init__(self, qwen: QwenClient, max_images: int = 8) -> None:
        self.qwen = qwen
        self.max_images = max_images
        self.warnings: list[str] = []

    def audit(self, requirements: list[Requirement], reports: list[Document]) -> list[Finding]:
        if not requirements:
            return []
        findings: list[Finding] = []
        for report in reports:
            processed = 0
            for image in report.fragments:
                if processed >= self.max_images:
                    break
                if image.kind != "image" or not image.image_path or Path(image.image_path).parent.name != "images":
                    continue
                requirement = self._nearest_requirement(image, report, requirements)
                if not requirement:
                    continue
                processed += 1
                try:
                    response = self.qwen.generate_json(
                        self._prompt(requirement, report.name, image.page),
                        self._schema(),
                        images=[Path(image.image_path)],
                        max_tokens=500,
                    )
                    if response.get("status") == "not_related":
                        findings.append(Finding(
                            id=f"vision-{image.id}",
                            check_id="vision.not_related",
                            type="vision_evidence",
                            severity=Severity.MEDIUM,
                            title=f"Изображение может не подтверждать п. {requirement.clause} ТЗ",
                            explanation=str(response.get("explanation") or "Модель не нашла на изображении ожидаемого содержания."),
                            expected=requirement.text[:700],
                            actual="Визуальная оценка Qwen: содержание не соответствует требованию",
                            confidence=0.5,
                            manual_review=True,
                            recommendation="Проверить изображение вручную; вывод vision-модели не является доказательством подмены.",
                            evidence=[requirement.source, image.ref(report.name)],
                        ))
                except QwenError as exc:
                    self.warnings.append(f"Vision {report.name}, стр. {image.page}: {exc}")
        return findings

    @staticmethod
    def _nearest_requirement(image: Fragment, report: Document, requirements: list[Requirement]) -> Requirement | None:
        context = " ".join(
            fragment.text for fragment in report.fragments
            if fragment.page == image.page and fragment.kind != "image"
        )
        scored = sorted(
            ((lexical_similarity(context, requirement.text), requirement) for requirement in requirements),
            key=lambda pair: pair[0], reverse=True,
        )
        if scored and scored[0][0] >= 0.015:
            return scored[0][1]
        return None

    @staticmethod
    def _prompt(requirement: Requirement, document_name: str, page: int) -> str:
        return (
            f"Документ: {document_name}, страница {page}. Пункт ТЗ {requirement.clause}: {requirement.title}.\n"
            f"Требование: {requirement.text[:3500]}\n\n"
            "Оцени только видимое содержание изображения. supported — изображение явно подтверждает "
            "требование; possible — может подтверждать, но деталей мало; not_related — видимое "
            "содержание явно относится к другой работе; uncertain — качество или ракурс не позволяют "
            "оценить. Не определяй подлинность и не выдумывай невидимые детали."
        )

    @staticmethod
    def _schema() -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["supported", "possible", "not_related", "uncertain"]},
                "explanation": {"type": "string"},
            },
            "required": ["status", "explanation"],
        }
