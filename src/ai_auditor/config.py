from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    ollama_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model: str = os.getenv("QWEN_MODEL", "qwen3.5:4b")
    num_ctx: int = int(os.getenv("QWEN_NUM_CTX", "8192"))
    request_timeout: float = float(os.getenv("QWEN_TIMEOUT", "300"))
    max_requirements: int = int(os.getenv("AUDIT_MAX_REQUIREMENTS", "0"))
    enable_ocr: bool = os.getenv("AUDIT_ENABLE_OCR", "true").lower() == "true"
    enable_vision: bool = os.getenv("AUDIT_ENABLE_VISION", "true").lower() == "true"
    max_vision_images: int = int(os.getenv("AUDIT_MAX_VISION_IMAGES", "8"))
    artifacts_dir: Path = Path(os.getenv("AUDIT_ARTIFACTS_DIR", "artifacts"))

    @property
    def chat_url(self) -> str:
        return f"{self.ollama_url.rstrip('/')}/api/chat"

    @property
    def tags_url(self) -> str:
        return f"{self.ollama_url.rstrip('/')}/api/tags"
