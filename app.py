from __future__ import annotations

import dataclasses
from datetime import datetime
from pathlib import Path

import streamlit as st

from ai_auditor.config import Settings
from ai_auditor.models import Severity
from ai_auditor.pipeline import AuditPipeline

st.set_page_config(page_title="AI-аудитор отчётности", page_icon="📑", layout="wide")
st.title("Локальный AI-аудитор отчётности")
st.caption("Qwen3.5-4B · документы обрабатываются локально · решение остаётся за специалистом")

with st.sidebar:
    st.header("Настройки")
    model = st.text_input("Модель Ollama", "qwen3.5:4b")
    ollama_url = st.text_input("URL Ollama", "http://localhost:11434")
    num_ctx = st.select_slider("Контекст", [4096, 8192, 16384], value=8192)
    enable_ocr = st.checkbox("OCR сканов на CPU", value=True)
    enable_vision = st.checkbox("Qwen-VL для изображений", value=True)
    st.info("Перед первым запуском: ollama pull qwen3.5:4b")

uploaded = st.file_uploader(
    "Документы одного отчётного комплекта",
    type=["pdf", "docx", "xlsx", "png", "jpg", "jpeg"],
    accept_multiple_files=True,
)
source_path = st.text_input("Или путь к папке одного комплекта на этом компьютере")

if st.button("Запустить проверку", type="primary", disabled=not uploaded and not source_path):
    run_dir = Path("artifacts") / datetime.now().strftime("ui_%Y%m%d_%H%M%S")
    if uploaded:
        source = run_dir / "input"
        source.mkdir(parents=True, exist_ok=True)
        for file in uploaded:
            (source / Path(file.name).name).write_bytes(file.getbuffer())
    else:
        source = Path(source_path)
    settings = dataclasses.replace(
        Settings(), model=model, ollama_url=ollama_url, num_ctx=num_ctx,
        enable_ocr=enable_ocr, enable_vision=enable_vision,
    )
    bar = st.progress(0.0)
    stage = st.empty()
    try:
        result, paths = AuditPipeline(settings).run(
            source,
            run_dir,
            lambda text, value: (bar.progress(value), stage.text(text)),
        )
        st.session_state.audit_result = result
        st.session_state.audit_paths = paths
        st.success(f"Проверка завершена: {len(result.findings)} замечаний")
    except Exception as exc:
        st.error(str(exc))
        st.exception(exc)

result = st.session_state.get("audit_result")
paths = st.session_state.get("audit_paths")
if result and paths:
    critical = sum(finding.severity in {Severity.CRITICAL, Severity.HIGH} for finding in result.findings)
    columns = st.columns(4)
    columns[0].metric("Замечания", len(result.findings))
    columns[1].metric("Критические / высокие", critical)
    columns[2].metric("Требования", len(result.requirements))
    columns[3].metric("Позиции затрат", len(result.cost_items))

    downloads = st.columns(3)
    for column, (kind, label) in zip(downloads, [("html", "HTML-отчёт"), ("json", "JSON"), ("csv", "CSV")]):
        column.download_button(
            f"Скачать {label}",
            data=paths[kind].read_bytes(),
            file_name=paths[kind].name,
            mime="text/html" if kind == "html" else "application/json" if kind == "json" else "text/csv",
        )

    if result.metadata.get("warnings"):
        with st.expander(f"Предупреждения обработки ({len(result.metadata['warnings'])})"):
            for warning in result.metadata["warnings"]:
                st.warning(warning)

    severity_filter = st.multiselect(
        "Критичность",
        [severity.value for severity in Severity],
        default=[severity.value for severity in Severity],
    )
    type_filter = st.multiselect(
        "Тип замечания",
        sorted({finding.type for finding in result.findings}),
        default=sorted({finding.type for finding in result.findings}),
    )
    document_map = {document.id: document for document in result.documents}
    for finding in result.findings:
        if finding.severity.value not in severity_filter or finding.type not in type_filter:
            continue
        with st.container(border=True):
            st.subheader(finding.title)
            st.write(f"**{finding.severity.value.upper()}** · {finding.type} · уверенность {finding.confidence:.0%}")
            st.write(finding.explanation)
            left, right = st.columns(2)
            left.markdown("**Ожидалось**")
            left.code(finding.expected or "—", language=None)
            right.markdown("**Указано / найдено**")
            right.code(finding.actual or "—", language=None)
            st.caption(finding.recommendation)
            with st.expander(f"Доказательства ({len(finding.evidence)})"):
                for ref in finding.evidence:
                    st.markdown(f"**{ref.document_name}**, страница {ref.page}, `{ref.fragment_id}`")
                    if ref.quote:
                        st.text(ref.quote)
                    image_path = ref.image_path
                    if not image_path and ref.document_id in document_map:
                        image_path = document_map[ref.document_id].metadata.get("page_images", {}).get(str(ref.page))
                    if image_path and Path(image_path).exists():
                        st.image(image_path, caption=f"{ref.document_name}, стр. {ref.page}")

    with st.expander("Извлечённые требования и позиции затрат"):
        tab1, tab2 = st.tabs(["Требования", "Затраты"])
        with tab1:
            st.dataframe([
                {"Пункт": item.clause, "Наименование": item.title, "Категория": item.category, "Условия": item.conditions}
                for item in result.requirements
            ], use_container_width=True)
        with tab2:
            st.dataframe([
                {
                    "Пункт": item.line_number, "Наименование": item.name, "Тип": item.kind,
                    "Количество": item.quantity, "Ставка": item.unit_price, "Сумма": item.amount,
                    "Факт. количество": item.actual_quantity, "Факт. ставка": item.actual_unit_price,
                    "Факт. сумма": item.actual_amount,
                }
                for item in result.cost_items
            ], use_container_width=True)
