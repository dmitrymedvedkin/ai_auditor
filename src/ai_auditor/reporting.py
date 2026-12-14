from __future__ import annotations

import csv
import html
import json
import os
from pathlib import Path

from .models import AuditResult, Document, Finding, Severity
from .qwen import QwenClient, QwenError

SEVERITY_ORDER = {
    Severity.CRITICAL: 0,
    Severity.HIGH: 1,
    Severity.MEDIUM: 2,
    Severity.LOW: 3,
    Severity.INFO: 4,
}


class ExplanationGenerator:
    def __init__(self, qwen: QwenClient) -> None:
        self.qwen = qwen
        self.warnings: list[str] = []

    def explain(self, findings: list[Finding]) -> None:
        selected = sorted(findings, key=lambda finding: SEVERITY_ORDER[finding.severity])[:15]
        if not selected:
            return
        payload = [
            {
                "id": finding.id,
                "type": finding.type,
                "expected": finding.expected[:500],
                "actual": finding.actual[:500],
                "fact": finding.explanation[:700],
            }
            for finding in selected
        ]
        prompt = (
            "Сформулируй для специалиста короткое объяснение каждого замечания. "
            "Используй только переданные факты, не добавляй новых обвинений и не изменяй числа. "
            "До 45 слов на замечание, по-русски.\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        schema = {
            "type": "object",
            "properties": {
                "explanations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}, "text": {"type": "string"}},
                        "required": ["id", "text"],
                    },
                }
            },
            "required": ["explanations"],
        }
        try:
            response = self.qwen.generate_json(prompt, schema, max_tokens=1600)
            explanations = {
                item["id"]: item["text"]
                for item in response.get("explanations", [])
                if item.get("id") and item.get("text")
            }
            for finding in selected:
                if finding.id in explanations:
                    finding.explanation = explanations[finding.id]
        except QwenError as exc:
            self.warnings.append(f"Формирование объяснений: {exc}")


class ReportWriter:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir

    def write(self, result: AuditResult) -> dict[str, Path]:
        json_path = self.run_dir / "audit.json"
        csv_path = self.run_dir / "findings.csv"
        html_path = self.run_dir / "report.html"
        json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        with csv_path.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=[
                "id", "check_id", "type", "severity", "title", "explanation",
                "expected", "actual", "confidence", "manual_review", "recommendation", "evidence",
            ])
            writer.writeheader()
            for finding in result.findings:
                writer.writerow({
                    "id": finding.id,
                    "check_id": finding.check_id,
                    "type": finding.type,
                    "severity": finding.severity.value,
                    "title": finding.title,
                    "explanation": finding.explanation,
                    "expected": finding.expected,
                    "actual": finding.actual,
                    "confidence": finding.confidence,
                    "manual_review": finding.manual_review,
                    "recommendation": finding.recommendation,
                    "evidence": " | ".join(
                        f"{ref.document_name}: стр. {ref.page}, {ref.fragment_id}"
                        for ref in finding.evidence
                    ),
                })
        html_path.write_text(self._html(result), encoding="utf-8")
        return {"json": json_path, "csv": csv_path, "html": html_path}

    def _html(self, result: AuditResult) -> str:
        counts = {
            severity.value: sum(finding.severity == severity for finding in result.findings)
            for severity in Severity
        }
        rows = []
        for finding in sorted(result.findings, key=lambda item: SEVERITY_ORDER[item.severity]):
            evidence = "".join(self._evidence_html(ref, result.documents) for ref in finding.evidence)
            rows.append(f"""
            <article class="finding {finding.severity.value}">
              <div class="finding-head">
                <span class="badge">{finding.severity.value.upper()}</span>
                <span class="confidence">Уверенность: {finding.confidence:.0%}</span>
              </div>
              <h3>{html.escape(finding.title)}</h3>
              <p>{html.escape(finding.explanation)}</p>
              <div class="compare">
                <div><b>Ожидалось</b><pre>{html.escape(finding.expected)}</pre></div>
                <div><b>Указано / найдено</b><pre>{html.escape(finding.actual)}</pre></div>
              </div>
              <p><b>Тип:</b> {html.escape(finding.type)} · <b>Правило:</b> {html.escape(finding.check_id)}</p>
              <p><b>Рекомендация:</b> {html.escape(finding.recommendation)}</p>
              <details open><summary>Исходные доказательства ({len(finding.evidence)})</summary>{evidence}</details>
            </article>""")
        warnings = "".join(f"<li>{html.escape(str(warning))}</li>" for warning in result.metadata.get("warnings", []))
        documents = "".join(
            f"<li>{html.escape(document.name)} — {document.role.value}, страниц: {document.page_count}</li>"
            for document in result.documents
        )
        return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>AI-аудит отчётности</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1280px;margin:0 auto;padding:24px;background:#f5f7fb;color:#172033}}
h1{{margin-bottom:4px}}.summary{{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0}}.metric{{background:white;padding:14px 20px;border-radius:10px;box-shadow:0 2px 8px #0001}}
.finding{{background:white;border-left:5px solid #8894a8;border-radius:10px;padding:20px;margin:18px 0;box-shadow:0 2px 10px #0001}}
.finding.critical{{border-color:#a5102a}}.finding.high{{border-color:#d64545}}.finding.medium{{border-color:#d18b00}}.finding.low{{border-color:#3574b8}}
.finding-head{{display:flex;justify-content:space-between}}.badge{{font-weight:700;font-size:12px}}.confidence{{color:#5c6678}}
.compare{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}pre{{white-space:pre-wrap;background:#f2f4f8;padding:12px;border-radius:8px;max-height:260px;overflow:auto}}
.evidence{{border-top:1px solid #e2e6ed;padding:12px 0}}.evidence img{{max-width:100%;max-height:850px;object-fit:contain;border:1px solid #ccd3df;border-radius:6px}}
.quote{{white-space:pre-wrap;background:#f7f8fa;padding:10px;border-radius:6px}}.warnings{{background:#fff5da;padding:14px;border-radius:8px}}
@media(max-width:750px){{.compare{{grid-template-columns:1fr}}}}
</style></head><body>
<h1>AI-аудит отчётности</h1>
<div>Локальная модель: <b>{html.escape(result.model)}</b> · Сформировано: {result.created_at.isoformat()}</div>
<div class="summary"><div class="metric"><b>{len(result.findings)}</b><br>замечаний</div>
<div class="metric"><b>{counts['critical'] + counts['high']}</b><br>критических и высоких</div>
<div class="metric"><b>{len(result.requirements)}</b><br>требований проверено</div>
<div class="metric"><b>{len(result.cost_items)}</b><br>позиций затрат</div></div>
<p>Результат является первичной проверкой и требует решения специалиста, а не автоматического отклонения комплекта.</p>
<details><summary>Документы в комплекте</summary><ul>{documents}</ul></details>
{f'<div class="warnings"><b>Предупреждения обработки</b><ul>{warnings}</ul></div>' if warnings else ''}
{''.join(rows) if rows else '<h2>Замечаний не найдено</h2><p>Это не доказывает отсутствие ошибок: проверьте охват и предупреждения обработки.</p>'}
</body></html>"""

    def _evidence_html(self, ref, documents: list[Document]) -> str:
        image_path = ref.image_path
        if not image_path:
            document = next((item for item in documents if item.id == ref.document_id), None)
            if document:
                image_path = document.metadata.get("page_images", {}).get(str(ref.page))
        image_html = ""
        if image_path and Path(image_path).exists():
            relative = os.path.relpath(image_path, self.run_dir).replace("\\", "/")
            image_html = f'<a href="{html.escape(relative)}" target="_blank"><img src="{html.escape(relative)}" loading="lazy" alt="Страница {ref.page}"></a>'
        section = ""
        document = next((item for item in documents if item.id == ref.document_id), None)
        if document:
            fragment = next((item for item in document.fragments if item.id == ref.fragment_id), None)
            if fragment and fragment.section:
                section = f" · {html.escape(fragment.section)}"
        return f"""<div class="evidence"><b>{html.escape(ref.document_name)}</b> · страница {ref.page}{section}<br>
        <code>{html.escape(ref.fragment_id)}</code><div class="quote">{html.escape(ref.quote)}</div>{image_html}</div>"""
