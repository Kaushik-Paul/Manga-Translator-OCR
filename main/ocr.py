"""
OCR for manga bubbles: manga-ocr runs on Modal, the crop preprocessing and
candidate scoring run locally.

The Modal services are defined in `main/scripts/modal_ocr_service.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
from threading import Lock

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .config import settings

logger = logging.getLogger(__name__)
_MODAL_OCR_APP_NAME = "manga-ocr-service"
_MODAL_OCR_CLS_NAME = "MangaOCRCPU"


@dataclass(frozen=True)
class OCRReading:
    """OCR text and how sure manga-ocr's decoder was of it.

    `confidence` is the mean and `min_confidence` the lowest probability of
    the generated tokens; both are None when the service gave no scores.
    `error` holds the message when the Modal call itself failed, so callers
    can tell a broken service from a crop with no text.
    """

    text: str
    confidence: float | None = None
    min_confidence: float | None = None
    error: str | None = None


class ModalOCREngine:
    """
    Japanese manga OCR that sends manga-ocr inference to the Modal CPU service.

    Handles vertical/horizontal text, furigana and varied fonts. Crops are
    tightened with the detector mask, and noisy results are refined with
    several preprocessed variants sent in one batched Modal call.
    Singleton: the Modal handle is created once and reused.
    """

    _instance: ModalOCREngine | None = None
    _modal_ocr = None
    _modal_lock = Lock()
    _COMMON_JP_PATTERNS = (
        "です",
        "ます",
        "ない",
        "する",
        "して",
        "それ",
        "これ",
        "お",
        "あ",
        "ん",
    )

    def __new__(cls) -> ModalOCREngine:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _ensure_modal(self) -> None:
        if self._modal_ocr is not None:
            return
        with self._modal_lock:
            if self._modal_ocr is not None:
                return
            import modal

            logger.debug(
                "Connecting to Modal OCR service (%s.%s)...",
                _MODAL_OCR_APP_NAME,
                _MODAL_OCR_CLS_NAME,
            )
            MangaOCRCls = modal.Cls.from_name(_MODAL_OCR_APP_NAME, _MODAL_OCR_CLS_NAME)
            self._modal_ocr = MangaOCRCls()
            logger.debug("Connected to Modal OCR service.")

    def _run_manga_ocr(self, image: NDArray) -> OCRReading:
        """Send the image to Modal for manga-ocr inference."""
        self._ensure_modal()
        png_bytes = self._encode_png(image)

        try:
            return _reading_from_service(self._modal_ocr.ocr_scored.remote(png_bytes))
        except Exception as e:
            logger.warning("Modal OCR call failed: %s", e)
            return OCRReading("", error=str(e))

    @staticmethod
    def _encode_png(image: NDArray) -> bytes:
        """Convert a BGR numpy image to PNG bytes."""
        import io

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        return buf.getvalue()

    def extract_text(self, image: NDArray, region_mask: NDArray | None = None) -> str:
        """Extract text (see extract_reading)."""
        return self.extract_reading(image, region_mask).text

    def extract_reading(
        self, image: NDArray, region_mask: NDArray | None = None
    ) -> OCRReading:
        """
        Extract text and its confidence with parallel multi-pass refinement.

        The base OCR call is made first. If multipass refinement is needed,
        all 4 image variants are sent to Modal in a single batched .map() call
        instead of 4 sequential round-trips.
        """
        self._ensure_modal()
        crop = self._crop_with_mask(image, region_mask)
        base = self._run_manga_ocr(crop)
        area = crop.shape[0] * crop.shape[1]
        should_refine = not base.text or area >= 50000 or self._is_noisy_text(base.text)
        if not should_refine:
            return base

        # Batch all variants into a single .map() call for parallel inference
        variants = self._build_preprocess_variants(crop)
        variant_bytes = [self._encode_png(v) for v in variants]

        try:
            results = [
                _reading_from_service(r)
                for r in self._modal_ocr.ocr_scored.map(variant_bytes)
            ]
        except Exception as e:
            logger.warning("Modal OCR .map() failed, returning base text: %s", e)
            return base

        candidates = [r for r in [base, *results] if r.text]
        if not candidates:
            return OCRReading("")
        return max(candidates, key=lambda r: self._score_candidate(r.text))

    def _crop_with_mask(self, image: NDArray, region_mask: NDArray | None) -> NDArray:
        """Tighten the OCR crop using the detector mask when available."""
        if region_mask is None or region_mask.shape[:2] != image.shape[:2]:
            return image

        if region_mask.max() > 1:
            _, binary = cv2.threshold(region_mask, 127, 255, cv2.THRESH_BINARY)
        else:
            binary = (region_mask > 0).astype(np.uint8) * 255

        non_zero = cv2.countNonZero(binary)
        if non_zero < 20:
            return image

        x, y, w, h = cv2.boundingRect(binary)
        pad_x = max(8, int(w * 0.35))
        pad_y = max(8, int(h * 0.45))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(image.shape[1], x + w + pad_x)
        y2 = min(image.shape[0], y + h + pad_y)
        return image[y1:y2, x1:x2].copy()

    def _is_noisy_text(self, text: str) -> bool:
        """Heuristic for OCR text that likely needs multi-pass refinement."""
        t = text.strip()
        if not t:
            return True

        invalid = sum(1 for c in t if not _is_common_ocr_char(c))
        punctuation = sum(1 for c in t if c in "…．．。、・,.:;!?！？♡♥❤～〜")
        kana = sum(1 for c in t if _is_kana(c))
        kanji = sum(1 for c in t if _is_kanji(c))

        if invalid > max(2, len(t) // 8):
            return True
        if len(t) >= 24 and kanji == 0 and kana > 12 and punctuation > 6:
            return True
        if len(t) >= 18 and punctuation > len(t) * 0.35:
            return True
        return False

    def _score_candidate(self, text: str) -> float:
        """Score OCR candidate quality using lightweight Japanese-text heuristics."""
        t = text.strip()
        if not t:
            return -1e9

        score = 0.0
        kanji = sum(1 for c in t if _is_kanji(c))
        kana = sum(1 for c in t if _is_kana(c))
        punctuation = sum(1 for c in t if c in "…．．。、・,.:;!?！？♡♥❤～〜")
        invalid = sum(1 for c in t if not _is_common_ocr_char(c))

        score += kanji * 2.0 + kana * 1.2
        score -= punctuation * 0.35
        score -= invalid * 3.0

        for token in self._COMMON_JP_PATTERNS:
            score += t.count(token) * 1.7

        repeated = len(re.findall(r"(.)\1{4,}", t))
        score -= repeated * 2.5

        if "。" in t or "、" in t:
            score += 1.0
        if len(t) < 2:
            score -= 2.0
        return score

    def _build_preprocess_variants(self, image: NDArray) -> list[NDArray]:
        """Generate a small set of OCR-friendly image variants."""
        variants: list[NDArray] = []

        variants.append(cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        variants.append(cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR))

        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR))

        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        sharp = cv2.filter2D(image, -1, kernel)
        variants.append(sharp)

        return variants


def get_ocr_engine(lang: str = "ja"):
    """
    Return the configured OCR engine (Modal by default, or local GPU/CPU).

    Args:
        lang: Source language. Only "ja" is supported for OCR.
    """
    if lang != "ja":
        logger.warning(
            "OCR language '%s' is not supported; falling back to manga-ocr (ja).",
            lang,
        )
    if settings.model_backend == "local":
        from .colab.local_models import LocalOCREngine

        return LocalOCREngine()
    return ModalOCREngine()


def _reading_from_service(result: object) -> OCRReading:
    """Turn an `ocr_scored` reply ({"text", "confidence", "min_confidence"})
    into an OCRReading, tolerating a plain string."""
    if isinstance(result, dict):
        return OCRReading(
            text=str(result.get("text") or "").strip(),
            confidence=result.get("confidence"),
            min_confidence=result.get("min_confidence"),
        )
    return OCRReading(str(result or "").strip())


def _is_kanji(char: str) -> bool:
    return "\u4e00" <= char <= "\u9fff"


def _is_kana(char: str) -> bool:
    return ("\u3040" <= char <= "\u30ff") or char == "ー"


def _is_common_ocr_char(char: str) -> bool:
    if char.isspace():
        return True
    if _is_kanji(char) or _is_kana(char):
        return True
    if char.isdigit():
        return True
    return char in "…．．。、・,.:;!?！？♡♥❤～〜「」『』（）()[]【】<>＞＜+-*/=＿ー"
