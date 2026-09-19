from __future__ import annotations

import json
import logging
import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from boe_rag.config import Settings
from boe_rag.utils import clean_text

logger = logging.getLogger(__name__)


class OCRBackend(ABC):
    @abstractmethod
    def recognize(self, image_path: Path) -> str:
        raise NotImplementedError


class DisabledOCR(OCRBackend):
    def recognize(self, image_path: Path) -> str:
        return ""


class TesseractOCR(OCRBackend):
    def __init__(self, languages: str = "spa+eng") -> None:
        self.languages = languages
        if not shutil.which("tesseract"):
            raise RuntimeError(
                "Tesseract is not installed. Use the Docker image or install tesseract-ocr-spa."
            )

    def recognize(self, image_path: Path) -> str:
        command = [
            "tesseract",
            str(image_path),
            "stdout",
            "-l",
            self.languages,
            "--oem",
            "1",
            "--psm",
            "6",
            "quiet",
        ]
        result = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=180,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Tesseract failed: {result.stderr.strip()}")
        return clean_text(result.stdout)


class PaddleOCRBackend(OCRBackend):
    """Compatibility wrapper for both PaddleOCR 2.x and 3.x result objects."""

    def __init__(self, lang: str = "es") -> None:
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR is not installed. Build with Dockerfile.paddle or install the optional packages."
            ) from exc
        kwargs: dict[str, Any] = {"lang": lang}
        try:
            self.engine = PaddleOCR(use_doc_orientation_classify=True, **kwargs)
        except TypeError:
            self.engine = PaddleOCR(use_angle_cls=True, **kwargs)

    @staticmethod
    def _collect_text(value: Any) -> list[str]:
        found: list[str] = []
        if value is None:
            return found
        if isinstance(value, str):
            return [value]
        if isinstance(value, dict):
            for key in ("rec_texts", "texts", "text", "markdown"):
                if key in value:
                    found.extend(PaddleOCRBackend._collect_text(value[key]))
            if not found:
                for child in value.values():
                    found.extend(PaddleOCRBackend._collect_text(child))
            return found
        if isinstance(value, (list, tuple)):
            # Legacy result: [box, (text, score)]
            if (
                len(value) == 2
                and isinstance(value[1], (list, tuple))
                and value[1]
                and isinstance(value[1][0], str)
            ):
                return [value[1][0]]
            for child in value:
                found.extend(PaddleOCRBackend._collect_text(child))
            return found
        for attr in ("json", "res", "to_dict"):
            candidate = getattr(value, attr, None)
            if candidate is None:
                continue
            try:
                candidate = candidate() if callable(candidate) else candidate
                if isinstance(candidate, str):
                    candidate = json.loads(candidate)
                found.extend(PaddleOCRBackend._collect_text(candidate))
                if found:
                    return found
            except Exception:  # pragma: no cover - third-party result variants
                continue
        return found

    def recognize(self, image_path: Path) -> str:
        try:
            result = self.engine.predict(input=str(image_path))
        except (AttributeError, TypeError):
            result = self.engine.ocr(str(image_path), cls=True)
        lines = [clean_text(item) for item in self._collect_text(result)]
        return clean_text("\n".join(item for item in lines if item))


def build_ocr_backend(settings: Settings) -> OCRBackend:
    backend = settings.ocr_backend
    if backend == "off":
        return DisabledOCR()
    if backend == "paddle":
        return PaddleOCRBackend(settings.paddle_lang)
    if backend == "tesseract":
        return TesseractOCR(settings.ocr_languages)
    # auto: prefer the predictable system binary and degrade gracefully.
    if shutil.which("tesseract"):
        return TesseractOCR(settings.ocr_languages)
    logger.warning("No OCR backend is available; scanned pages will remain empty")
    return DisabledOCR()
