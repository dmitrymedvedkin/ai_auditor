from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from ai_auditor.models import AuditResult
from ai_auditor.primary_docs import PrimaryDocumentAuditor
from ai_auditor.reporting import ReportWriter, SEVERITY_ORDER
from ai_auditor.rules import RuleEngine

ROOT = Path("artifacts/quality")
EXPECTED = json.loads((ROOT / "expected_findings.json").read_text(encoding="utf-8"))


def load(name: str) -> dict:
    return json.loads((ROOT / name / "audit.json").read_text(encoding="utf-8"))


def evidence(finding: dict, *, page: int | None = None, role: str | None = None, documents: list[dict]) -> bool:
    roles = {document["id"]: document["role"] for document in documents}
    for ref in finding.get("evidence", []):
        if page is not None and ref["page"] != page:
            continue
        if role is not None and roles.get(ref["document_id"]) != role:
            continue
        return True
    return False


def semantic(finding: dict, clause: str | None = None) -> bool:
    if not finding["check_id"].startswith("semantic."):
        return False
    return clause is None or re.search(
        rf"(?<![\d.]){re.escape(clause)}(?![\d.])", finding["title"]
    ) is not None


def classify(expected_id: str, findings: list[dict], documents: list[dict]) -> str:
    def any_finding(predicate) -> bool:
        return any(predicate(finding) for finding in findings)

    exact = {
        "D1-INV-01": lambda f: f["check_id"] == "cross.invoice_amount",
        "D1-INV-02": lambda f: f["check_id"] == "date.invoice_period" or (f["check_id"].startswith("date.") and evidence(f, role="invoice", documents=documents)),
        "D1-INV-03": lambda f: f["check_id"] == "date.invoice_before_act",
        "D1-CON-01": lambda f: semantic(f) and (
            f["title"].endswith(": 3.2") or ": 3.2." in f["title"]
        ),
        "D1-CON-02": lambda f: f["check_id"].startswith("date.") and evidence(f, page=3, role="content_report", documents=documents),
        "D1-CON-03": lambda f: f["check_id"].startswith("date.") and evidence(f, page=4, role="content_report", documents=documents),
        "D1-CON-04": lambda f: f["check_id"] == "content.mailing_quantity" and evidence(f, page=5, role="content_report", documents=documents),
        "D1-CON-05": lambda f: f["check_id"].startswith("date.") and evidence(f, page=5, role="content_report", documents=documents),
        "D1-CON-06": lambda f: f["check_id"].startswith("date.") and evidence(f, page=10, role="content_report", documents=documents),
        "D1-CON-07": lambda f: f["check_id"] == "time.invalid" and evidence(f, page=11, documents=documents),
        "D1-ACT-01": lambda f: f["check_id"] == "content.mailing_quantity" or (f["check_id"] == "financial.act_quantity" and "письм" in f["title"].lower()),
        "D1-FIN-01": lambda f: f["check_id"] == "primary.page_reference" and evidence(f, page=2, role="financial_report", documents=documents),
        "D1-FIN-02": lambda f: f["check_id"] == "primary.invoice_amount",
        "D1-FIN-03": lambda f: f["check_id"] == "primary.accounting_date",
        "D1-FIN-04": lambda f: f["check_id"] == "financial.unplanned_service" and "анализ продуктов" in f["title"].lower(),
        "D1-FIN-05": lambda f: f["check_id"] == "primary.accounting_total",
        "D1-FIN-06": lambda f: f["check_id"] == "primary.timesheet_period",
        "D1-FIN-07": lambda f: f["check_id"] == "primary.application_mismatch",
        "D1-FIN-08": lambda f: f["check_id"] == "contract.unallowed_profit",
        "D1-FIN-09": lambda f: f["check_id"] == "primary.salary_period",
        "D1-FIN-10": lambda f: f["check_id"] == "primary.tax_period",
        "D1-FIN-11": lambda f: f["check_id"] == "primary.offer_mismatch",
        "D1-FIN-12": lambda f: f["check_id"] == "primary.payment_missing" and "11095" in f["title"],
        "D1-FIN-13": lambda f: f["check_id"] == "primary.invoice_missing" and "9999" in f["title"],
        "D1-FIN-14": lambda f: f["check_id"] == "primary.subscription_period",
        "D1-FIN-15": lambda f: f["check_id"] == "primary.explanatory_amount",
        "D2-ACT-01": lambda f: f["check_id"] == "format.act_attachment",
        "D2-ACT-02": lambda f: f["check_id"] == "format.act_service_wording",
        "D2-CON-01": lambda f: f["check_id"] == "format.content_title",
        "D2-CON-02": lambda f: f["check_id"] == "format.content_numbering",
        "D2-FIN-01": lambda f: f["check_id"] == "format.financial_title",
        "D2-FIN-02": lambda f: f["check_id"] == "primary.timesheet_number",
        "D3-UPD-01": lambda f: f["check_id"] == "cross.upd_missing",
        "D3-CON-01": lambda f: f["check_id"] == "date.service_period" and evidence(f, page=16, documents=documents),
        "D3-FIN-01": lambda f: f["check_id"] == "financial.calculation_structure",
        "D3-FIN-02": lambda f: f["check_id"] == "financial.calculation_values",
        "D3-FIN-03": lambda f: f["check_id"] == "currency.missing_rate",
    }
    if expected_id in exact and any_finding(exact[expected_id]):
        return "detected"
    partial = {
        "D1-ACT-01": lambda f: f["type"] in {"arithmetic", "cross_document"} and evidence(f, role="act", documents=documents),
        "D1-FIN-02": lambda f: f["type"] in {"arithmetic", "cross_document"} and "180" in f["actual"] + f["expected"],
        "D1-FIN-05": lambda f: f["check_id"] == "arithmetic.total" and evidence(f, role="financial_report", documents=documents),
        "D2-CON-03": lambda f: semantic(f) and ": 4." in f["title"],
        "D2-CON-04": lambda f: semantic(f) and ": 4." in f["title"],
        "D3-CON-01": lambda f: semantic(f, "3.2") or (f["check_id"].startswith("date.") and evidence(f, page=16, documents=documents)),
        "D3-FIN-02": lambda f: f["check_id"] in {"cross.unit", "cross.unit_price"} and evidence(f, role="financial_report", documents=documents),
    }
    if expected_id in partial and any_finding(partial[expected_id]):
        return "partial"
    return "missed"


def refresh_rules(name: str) -> None:
    path = ROOT / name
    result = AuditResult(**load(name))
    documents = result.documents
    primary = PrimaryDocumentAuditor(documents)
    existing = {(item.kind, item.source.document_id, item.line_number, item.name) for item in result.cost_items}
    result.cost_items.extend(item for item in primary.cost_items() if (item.kind, item.source.document_id, item.line_number, item.name) not in existing)
    preserved = [finding for finding in result.findings if finding.check_id.startswith(("semantic.", "vision."))]
    rules = RuleEngine(primary).audit(documents, result.cost_items)
    result.findings = preserved + rules
    result.findings.sort(key=lambda finding: SEVERITY_ORDER[finding.severity])
    result.metadata["coverage"].update({
        "cost_items": len(result.cost_items),
        "rule_findings": len(rules),
        "unverified_cost_items": sum(not item.verified for item in result.cost_items),
    })
    ReportWriter(path).write(result)


def main() -> None:
    if "--refresh-rules" in sys.argv:
        for number in (1, 2, 3):
            for kind in ("errors", "accepted"):
                refresh_rules(f"contract{number}_{kind}")
    report = {"contracts": {}, "totals": Counter(), "baseline": {"detected": 8, "partial": 3, "missed": 28, "expected": 39}}
    for number in (1, 2, 3):
        name = f"contract{number}_errors"
        result = load(name)
        findings = result["findings"]
        rows = []
        for expected in (item for item in EXPECTED if item["id"].startswith(f"D{number}-")):
            status = classify(expected["id"], findings, result["documents"])
            rows.append({**expected, "status": status})
            report["totals"][status] += 1
        report["contracts"][name] = {
            "requirements": len(result["requirements"]),
            "cost_items": len(result["cost_items"]),
            "findings": len(findings),
            "warnings": result["metadata"]["warnings"],
            "expected": rows,
            "actual_findings": [
                {
                    "check_id": finding["check_id"],
                    "title": finding["title"],
                    "expected": finding["expected"],
                    "actual": finding["actual"],
                    "pages": [ref["page"] for ref in finding["evidence"]],
                }
                for finding in findings
            ],
        }
        accepted = load(f"contract{number}_accepted")
        report["contracts"][f"contract{number}_accepted"] = {
            "scope": "all requirements" if number == 1 else ("first 5 requirements" if number == 2 else "first 2 requirements"),
            "requirements": len(accepted["requirements"]),
            "cost_items": len(accepted["cost_items"]),
            "findings": len(accepted["findings"]),
            "warnings": accepted["metadata"]["warnings"],
            "finding_types": dict(Counter(f["check_id"] for f in accepted["findings"])),
            "actual_findings": [
                {"check_id": f["check_id"], "title": f["title"], "actual": f["actual"]}
                for f in accepted["findings"]
            ],
        }
    report["totals"] = dict(report["totals"])
    report["confirmed_false_positives"] = []
    accepted2 = load("contract2_accepted")
    if any(finding["check_id"] == "cross.invoice_amount" for finding in accepted2["findings"]):
        report["confirmed_false_positives"].append({
            "contract": "contract2_accepted",
            "check_id": "cross.invoice_amount",
            "description": "123 428-57 ошибочно нормализовано; счёт на 123 428,57 ложно помечен как расхождение",
        })
    report["totals"]["expected"] = len(EXPECTED)
    report["totals"]["recall_exact"] = report["totals"].get("detected", 0) / len(EXPECTED)
    report["totals"]["recall_with_partial"] = (
        report["totals"].get("detected", 0) + report["totals"].get("partial", 0)
    ) / len(EXPECTED)
    (ROOT / "quality_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    labels = {"detected": "Найдено", "partial": "Частично", "missed": "Пропущено"}
    lines = [
        "# Оценка качества AI-аудитора",
        "",
        f"Эталон: {len(EXPECTED)} ошибок из комментариев заказчика. «Найдено» означает совпадение типа и места ошибки; "
        "«Частично» — система пометила нужный участок, но не сформулировала конкретный дефект. "
        "Комментарии не являются исчерпывающей разметкой, поэтому precision по дополнительным находкам не вычисляется.",
        "",
        "## Итог",
        "",
        f"- До доработки было точно найдено: 8 из 39 (20,5%); с учётом частичных: 11 из 39 (28,2%).",
        f"- Точно найдено: {report['totals'].get('detected', 0)} из {len(EXPECTED)} ({report['totals']['recall_exact']:.1%})",
        f"- С учётом частичных: {report['totals'].get('detected', 0) + report['totals'].get('partial', 0)} из {len(EXPECTED)} ({report['totals']['recall_with_partial']:.1%})",
        f"- Пропущено полностью: {report['totals'].get('missed', 0)}",
        f"- Подтверждённых ложных срабатываний детерминированных правил на принятых комплектах: {len(report['confirmed_false_positives'])}",
        "",
    ]
    for number in (1, 2, 3):
        name = f"contract{number}_errors"
        data = report["contracts"][name]
        lines.extend([
            f"## Договор {number}: ошибочный комплект",
            "",
            f"Проверено требований: {data['requirements']}; позиций затрат: {data['cost_items']}; "
            f"выдано замечаний: {data['findings']}; предупреждений: {len(data['warnings'])}.",
            "",
            "| ID | Статус | Эталонная ошибка |",
            "|---|---|---|",
        ])
        for item in data["expected"]:
            lines.append(f"| {item['id']} | {labels[item['status']]} | {item['description']} |")
        accepted = report["contracts"][f"contract{number}_accepted"]
        lines.extend([
            "",
            f"Принятый комплект ({accepted['scope']}): {accepted['findings']} замечаний; типы: {accepted['finding_types']}.",
            "",
        ])
    (ROOT / "QUALITY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report["totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
