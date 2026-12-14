from __future__ import annotations

from pathlib import Path
from typing import Any


class OCREngine:
    def __init__(self) -> None:
        from paddleocr import PaddleOCR

        try:
            self._engine = PaddleOCR(
                lang="ru",
                device="cpu",
                use_doc_orientation_classify=True,
                use_doc_unwarping=False,
                use_textline_orientation=True,
            )
        except TypeError:
            self._engine = PaddleOCR(lang="ru", use_angle_cls=True, show_log=False)

    def recognize(self, image_path: Path) -> list[dict[str, Any]]:
        if hasattr(self._engine, "predict"):
            raw = self._engine.predict(str(image_path))
            return self._modern(raw)
        return self._legacy(self._engine.ocr(str(image_path), cls=True))

    @staticmethod
    def _modern(raw: Any) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for page in raw:
            data = page.json if hasattr(page, "json") else page
            if hasattr(data, "get") and "res" in data:
                data = data["res"]
            texts = data.get("rec_texts", [])
            scores = data.get("rec_scores", [1.0] * len(texts))
            polys = data.get("rec_polys", data.get("dt_polys", [None] * len(texts)))
            for text, score, poly in zip(texts, scores, polys):
                bbox = OCREngine._bbox(poly)
                results.append({"text": text, "confidence": float(score), "bbox": bbox})
        return results

    @staticmethod
    def _legacy(raw: Any) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for page in raw or []:
            for item in page or []:
                if len(item) != 2:
                    continue
                poly, (text, score) = item
                results.append({"text": text, "confidence": float(score), "bbox": OCREngine._bbox(poly)})
        return results

    @staticmethod
    def _bbox(poly: Any) -> tuple[float, float, float, float] | None:
        if poly is None:
            return None
        try:
            points = poly.tolist() if hasattr(poly, "tolist") else poly
            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
            return min(xs), min(ys), max(xs), max(ys)
        except (TypeError, ValueError, IndexError):
            return None
