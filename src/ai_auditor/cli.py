from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from .config import Settings
from .pipeline import AuditPipeline
from .qwen import QwenError


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Локальный AI-аудитор отчётного комплекта")
    result.add_argument("source", type=Path, help="Папка одного отчётного комплекта или файл")
    result.add_argument("--out", type=Path, default=Path("artifacts/audit"), help="Папка результата")
    result.add_argument("--model", help="Имя модели Ollama, по умолчанию qwen3.5:4b")
    result.add_argument("--ollama-url", help="URL локального Ollama")
    result.add_argument("--num-ctx", type=int, help="Размер контекста, по умолчанию 8192")
    result.add_argument("--no-ocr", action="store_true", help="Отключить OCR сканов")
    result.add_argument("--no-vision", action="store_true", help="Отключить анализ изображений через Qwen-VL")
    result.add_argument("--max-requirements", type=int, default=0, help="Ограничить число проверяемых пунктов; 0 — все")
    result.add_argument("--preflight", action="store_true", help="Только проверить Ollama и модель")
    return result


def main() -> None:
    args = parser().parse_args()
    settings = Settings()
    overrides = {}
    if args.model:
        overrides["model"] = args.model
    if args.ollama_url:
        overrides["ollama_url"] = args.ollama_url
    if args.num_ctx:
        overrides["num_ctx"] = args.num_ctx
    if args.no_ocr:
        overrides["enable_ocr"] = False
    if args.no_vision:
        overrides["enable_vision"] = False
    if args.max_requirements:
        overrides["max_requirements"] = args.max_requirements
    settings = dataclasses.replace(settings, **overrides)
    try:
        pipeline = AuditPipeline(settings)
        if args.preflight:
            from .qwen import QwenClient
            QwenClient(settings, args.out / "qwen_cache").preflight()
            print(f"OK: {settings.model} доступна в {settings.ollama_url}")
            return
        result, paths = pipeline.run(args.source, args.out, lambda stage, value: print(f"[{value:>4.0%}] {stage}", flush=True))
        print(f"\nДокументов: {len(result.documents)}")
        print(f"Требований: {len(result.requirements)}")
        print(f"Позиций затрат: {len(result.cost_items)}")
        print(f"Замечаний: {len(result.findings)}")
        print(f"Предупреждений: {len(result.metadata['warnings'])}")
        for kind, path in paths.items():
            print(f"{kind.upper()}: {path.resolve()}")
    except (QwenError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
