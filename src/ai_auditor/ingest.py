from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

import fitz
import pdfplumber
from docx import Document as DocxDocument
from openpyxl import load_workbook
from PIL import Image

from .config import Settings
from .models import Document, DocumentRole, Fragment, stable_id
from .ocr import OCREngine

SUPPORTED = {".pdf", ".docx", ".xlsx", ".png", ".jpg", ".jpeg"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def classify_document(name: str, text: str) -> DocumentRole:
    sample = f"{name}\n{text[:12000]}".lower().replace("ё", "е")
    if name.lower().startswith("договор") or (
        "предмет договора" in sample and "цена договора" in sample and "техническ" in sample
    ):
        return DocumentRole.CONTRACT
    if "содержательный отчет" in sample or "содержательный отчёт" in sample:
        return DocumentRole.CONTENT_REPORT
    if "финансовый отчет" in sample or "финансовый отчёт" in sample:
        return DocumentRole.FINANCIAL_REPORT
    if "универсальный передаточный документ" in sample or re.search(r"\bупд\b", sample):
        return DocumentRole.UPD
    if "акт сдачи" in sample or "акт_сдачи" in sample or "акт_март" in sample:
        return DocumentRole.ACT
    if "счет на оплату" in sample or "счёт на оплату" in sample or "счет-фактура" in sample:
        return DocumentRole.INVOICE
    if "предмет договора" in sample and "техническое задание" in sample:
        return DocumentRole.CONTRACT
    if name.lower().startswith("договор"):
        return DocumentRole.CONTRACT
    return DocumentRole.OTHER


class DocumentIngestor:
    def __init__(self, settings: Settings, work_dir: Path) -> None:
        self.settings = settings
        self.work_dir = work_dir
        self.pages_dir = work_dir / "pages"
        self.images_dir = work_dir / "images"
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._ocr: OCREngine | None = None

    @property
    def ocr(self) -> OCREngine:
        if self._ocr is None:
            self._ocr = OCREngine()
        return self._ocr

    def discover(self, source: Path) -> list[Path]:
        if source.is_file():
            return [source] if source.suffix.lower() in SUPPORTED else []
        return sorted(
            (path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED),
            key=lambda path: str(path).lower(),
        )

    def ingest_all(self, source: Path) -> list[Document]:
        return [self.ingest(path) for path in self.discover(source)]

    def ingest(self, path: Path) -> Document:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return self._pdf(path)
        if suffix == ".docx":
            return self._docx(path)
        if suffix == ".xlsx":
            return self._xlsx(path)
        return self._image(path)

    def _base(self, path: Path, role: DocumentRole = DocumentRole.OTHER) -> Document:
        digest = sha256(path)
        return Document(
            id=stable_id(path.name, digest), path=str(path), name=path.name,
            role=role, sha256=digest, metadata={"page_images": {}, "warnings": []},
        )

    def _pdf(self, path: Path) -> Document:
        document = self._base(path)
        fragments: list[Fragment] = []
        with fitz.open(path) as pdf, pdfplumber.open(path) as table_pdf:
            document.page_count = len(pdf)
            for page_index, page in enumerate(pdf):
                page_number = page_index + 1
                page_path = self.pages_dir / f"{document.id}_p{page_number}.jpg"
                if not page_path.exists():
                    pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
                    pixmap.save(str(page_path), jpg_quality=85)
                document.metadata["page_images"][str(page_number)] = str(page_path)
                blocks = page.get_text("blocks", sort=True)
                page_text_parts: list[str] = []
                for block_index, block in enumerate(blocks):
                    if len(block) < 7 or block[6] != 0:
                        continue
                    text = re.sub(r"[ \t]+", " ", block[4]).strip()
                    if not text:
                        continue
                    page_text_parts.append(text)
                    bbox = tuple(float(value) for value in block[:4])
                    fragments.append(Fragment(
                        id=stable_id(document.id, page_number, "b", block_index),
                        document_id=document.id, page=page_number, text=text,
                        kind="text", bbox=bbox,
                    ))
                page_text = "\n".join(page_text_parts)
                if (
                    len(page_text) > 200
                    and len(re.findall(r"\d[\d\s]*[ ,.]\d{2}", page_text)) >= 2
                    and re.search(r"стоимость|итого|калькуляц|к оплате", page_text, re.IGNORECASE)
                ):
                    layout_text = table_pdf.pages[page_index].extract_text(layout=True) or ""
                    if layout_text.strip():
                        fragments.append(Fragment(
                            id=stable_id(document.id, page_number, "layout"),
                            document_id=document.id, page=page_number,
                            text=layout_text, kind="table", section="Табличное представление",
                        ))
                if len(page_text.strip()) < 200 or (len(page_text.strip()) < 700 and page.get_images(full=True)):
                    if self.settings.enable_ocr:
                        try:
                            ocr_items = self.ocr.recognize(page_path)
                            for item_index, item in enumerate(ocr_items):
                                if not item["text"].strip():
                                    continue
                                fragments.append(Fragment(
                                    id=stable_id(document.id, page_number, "ocr", item_index),
                                    document_id=document.id, page=page_number,
                                    text=item["text"], kind="ocr", bbox=item["bbox"],
                                    confidence=item["confidence"], image_path=str(page_path),
                                ))
                        except Exception as exc:
                            warning = f"OCR, страница {page_number}: {exc}"
                            if warning not in document.metadata["warnings"]:
                                document.metadata["warnings"].append(warning)
                    fragments.append(Fragment(
                        id=stable_id(document.id, page_number, "page-image"),
                        document_id=document.id, page=page_number, kind="image",
                        image_path=str(page_path), text=f"Изображение страницы {page_number}",
                    ))
                fragments.extend(self._embedded_images(document.id, page, page_number))
        document.fragments = fragments
        full_text = "\n".join(fragment.text for fragment in fragments if fragment.kind != "image")
        document.role = classify_document(path.name, full_text)
        document.metadata["text_length"] = len(full_text)
        return document

    def _embedded_images(self, document_id: str, page: fitz.Page, page_number: int) -> list[Fragment]:
        fragments: list[Fragment] = []
        for image_index, image_info in enumerate(page.get_images(full=True)):
            xref = image_info[0]
            try:
                payload = page.parent.extract_image(xref)
                if len(payload["image"]) < 10_000:
                    continue
                extension = payload.get("ext", "png")
                image_path = self.images_dir / f"{document_id}_p{page_number}_i{image_index}.{extension}"
                if not image_path.exists():
                    image_path.write_bytes(payload["image"])
                with Image.open(io.BytesIO(payload["image"])) as image:
                    if image.width < 100 or image.height < 100:
                        continue
                fragments.append(Fragment(
                    id=stable_id(document_id, page_number, "image", image_index),
                    document_id=document_id, page=page_number, kind="image",
                    image_path=str(image_path), text=f"Изображение на странице {page_number}",
                ))
            except Exception:
                continue
        return fragments

    def _docx(self, path: Path) -> Document:
        source = DocxDocument(path)
        fragments: list[Fragment] = []
        document = self._base(path)
        for index, paragraph in enumerate(source.paragraphs):
            text = paragraph.text.strip()
            if text:
                fragments.append(Fragment(
                    id=stable_id(document.id, "p", index), document_id=document.id,
                    page=1, text=text, section=f"Абзац {index + 1}",
                ))
        for table_index, table in enumerate(source.tables):
            for row_index, row in enumerate(table.rows):
                text = "\t".join(cell.text.strip() for cell in row.cells)
                if text.strip("\t "):
                    fragments.append(Fragment(
                        id=stable_id(document.id, "t", table_index, row_index),
                        document_id=document.id, page=table_index + 1, text=text,
                        kind="table", section=f"Таблица {table_index + 1}, строка {row_index + 1}",
                    ))
        document.fragments = fragments
        document.page_count = max((fragment.page for fragment in fragments), default=1)
        document.role = classify_document(path.name, "\n".join(f.text for f in fragments))
        return document

    def _xlsx(self, path: Path) -> Document:
        workbook = load_workbook(path, read_only=True, data_only=False)
        fragments: list[Fragment] = []
        document = self._base(path)
        for sheet_index, sheet in enumerate(workbook.worksheets, 1):
            for row_index, row in enumerate(sheet.iter_rows(), 1):
                values = ["" if cell.value is None else str(cell.value) for cell in row]
                text = "\t".join(values).strip("\t ")
                if text:
                    fragments.append(Fragment(
                        id=stable_id(document.id, sheet.title, row_index),
                        document_id=document.id, page=sheet_index, text=text,
                        kind="table", section=f"Лист {sheet.title}, строка {row_index}",
                    ))
        document.fragments = fragments
        document.page_count = len(workbook.worksheets)
        document.role = classify_document(path.name, "\n".join(f.text for f in fragments))
        return document

    def _image(self, path: Path) -> Document:
        document = self._base(path, DocumentRole.PRIMARY)
        fragments = [Fragment(
            id=stable_id(document.id, "image"), document_id=document.id,
            page=1, kind="image", image_path=str(path), text=path.name,
        )]
        if self.settings.enable_ocr:
            for index, item in enumerate(self.ocr.recognize(path)):
                fragments.append(Fragment(
                    id=stable_id(document.id, "ocr", index), document_id=document.id,
                    page=1, text=item["text"], kind="ocr", bbox=item["bbox"],
                    confidence=item["confidence"], image_path=str(path),
                ))
        document.fragments = fragments
        document.page_count = 1
        document.role = classify_document(path.name, "\n".join(f.text for f in fragments))
        return document
