from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from ai_auditor.config import Settings
from ai_auditor.ingest import DocumentIngestor
from ai_auditor.models import AuditResult
from ai_auditor.primary_docs import PrimaryDocumentAuditor
from ai_auditor.reporting import ReportWriter, SEVERITY_ORDER
from ai_auditor.rules import RuleEngine
from ai_auditor.tables import DeterministicTables

ROOT = Path("artifacts/synthetic_quality")
SOURCE = Path("синтетические данные")
EXPECTED = json.loads((ROOT / "expected_findings.json").read_text(encoding="utf-8"))


def result_path(number: int, accepted: bool) -> Path:
    return ROOT / f"contract{number}_{'accepted' if accepted else 'errors'}"


def ingest(number: int, accepted: bool) -> None:
    variant = "Принятый" if accepted else "С ошибками"
    source = SOURCE / f"Договор {number}" / variant
    run_dir = result_path(number, accepted)
    documents = DocumentIngestor(Settings(enable_vision=False, enable_ocr="--no-ocr" not in sys.argv), run_dir).ingest_all(source)
    primary = PrimaryDocumentAuditor(documents)
    items = DeterministicTables().extract(documents) + primary.cost_items()
    findings = RuleEngine(primary).audit(documents, items)
    findings.sort(key=lambda finding: SEVERITY_ORDER[finding.severity])
    result = AuditResult(
        model="deterministic-preflight",
        documents=documents,
        cost_items=items,
        findings=findings,
        metadata={"source": str(source), "warnings": [], "coverage": {"cost_items": len(items), "rule_findings": len(findings)}},
    )
    ReportWriter(run_dir).write(result)


def refresh(number: int, accepted: bool) -> None:
    run_dir = result_path(number, accepted)
    result = AuditResult(**json.loads((run_dir / "audit.json").read_text(encoding="utf-8")))
    primary = PrimaryDocumentAuditor(result.documents)
    existing = {(item.kind, item.source.document_id, item.line_number, item.name) for item in result.cost_items}
    result.cost_items.extend(item for item in primary.cost_items() if (item.kind, item.source.document_id, item.line_number, item.name) not in existing)
    preserved = [finding for finding in result.findings if finding.check_id.startswith(("semantic.", "vision."))]
    rules = RuleEngine(primary).audit(result.documents, result.cost_items)
    result.findings = preserved + rules
    result.findings.sort(key=lambda finding: SEVERITY_ORDER[finding.severity])
    result.metadata["coverage"].update({"cost_items": len(result.cost_items), "rule_findings": len(rules)})
    ReportWriter(run_dir).write(result)


def main() -> None:
    if "--ingest" in sys.argv or "--refresh-rules" in sys.argv:
        operation = ingest if "--ingest" in sys.argv else refresh
        for number in (4, 5):
            for accepted in (False, True):
                operation(number, accepted)
    report = {"contracts": {}, "totals": Counter()}
    for number in (4, 5):
        name = f"contract{number}_errors"
        data = json.loads((result_path(number, False) / "audit.json").read_text(encoding="utf-8"))
        expected = [item for item in EXPECTED if item["contract"] == number]
        rows = [{
            **item,
            "status": "detected" if any(
                finding["check_id"] == item["check_id"]
                and (not item.get("title_contains") or item["title_contains"].lower() in finding["title"].lower())
                for finding in data["findings"]
            ) else "missed",
        } for item in expected]
        report["totals"]["detected"] += sum(row["status"] == "detected" for row in rows)
        report["totals"]["missed"] += sum(row["status"] == "missed" for row in rows)
        report["contracts"][name] = {
            "findings": len(data["findings"]),
            "expected": rows,
            "actual_findings": [{"check_id": f["check_id"], "title": f["title"], "expected": f["expected"], "actual": f["actual"]} for f in data["findings"]],
        }
        accepted_data = json.loads((result_path(number, True) / "audit.json").read_text(encoding="utf-8"))
        deterministic = [f for f in accepted_data["findings"] if not f["check_id"].startswith(("semantic.", "vision.", "image."))]
        report["contracts"][f"contract{number}_accepted"] = {
            "findings": len(accepted_data["findings"]),
            "deterministic_findings": [{"check_id": f["check_id"], "title": f["title"], "expected": f["expected"], "actual": f["actual"]} for f in deterministic],
            "finding_types": dict(Counter(f["check_id"] for f in accepted_data["findings"])),
        }
    report["totals"]["expected"] = len(EXPECTED)
    report["totals"]["recall"] = report["totals"]["detected"] / len(EXPECTED)
    (ROOT / "synthetic_quality_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Проверка на синтетических договорах 4 и 5",
        "",
        "Документы созданы специально для независимой проверки. Метрика отражает только обнаружение заложенных ошибок, а не полноту аудита в целом.",
        "",
        f"- Найдено: {report['totals']['detected']} из {len(EXPECTED)} ({report['totals']['recall']:.1%})",
        f"- Пропущено: {report['totals']['missed']}",
        "",
    ]
    for number in (4, 5):
        data = report["contracts"][f"contract{number}_errors"]
        accepted = report["contracts"][f"contract{number}_accepted"]
        lines.extend([
            f"## Договор {number}", "",
            f"Точно найдено: {sum(row['status'] == 'detected' for row in data['expected'])} из {len(data['expected'])}.",
            "",
            "| ID | Статус | Заложенная ошибка |", "|---|---|---|",
            *[f"| {row['id']} | {'Найдено' if row['status'] == 'detected' else 'Пропущено'} | {row['description']} |" for row in data["expected"]],
            "",
            f"Всего замечаний: {data['findings']}. Детерминированных замечаний на принятом комплекте: {len(accepted['deterministic_findings'])}.",
            "",
        ])
    lines.extend([
        "## Ручной разбор ограничений",
        "",
        "- В договоре 4 не засчитаны C4-FIN-01 и C4-FIN-10: замечания получили смешанное наименование услуги и были привязаны не к той строке.",
        "- C4-FIN-06 пропущен: реквизиты строки сервиса рассылок не попали в её документный блок, поэтому расхождение счёта-оферты не обнаружено.",
        "- На принятом договоре 4 есть три детерминированных ложных замечания: `primary.page_reference`, `primary.invoice_amount`, `cross.unit`.",
        "- Общая причина находится в границах блока однострочных строк таблицы (`primary_docs.py`, расчёт `start`/`end` в `parse_financial_rows`): реквизиты могут исключаться из текущей строки и присваиваться соседней.",
        "- Семантические замечания Qwen на принятых комплектах учтены отдельно и не смешаны с детерминированными ложными срабатываниями.",
        "- Полный аудит выполнен с OCR и Qwen, без Qwen-VL; генерация изображений и проверка монтажа в этом тесте не оценивались.",
        "",
    ])
    (ROOT / "SYNTHETIC_QUALITY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report["totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
