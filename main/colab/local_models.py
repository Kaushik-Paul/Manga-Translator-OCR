"""
Local GPU/CPU implementations of the three ML models (detector, OCR, LaMa).

Used when `MODEL_BACKEND=local` (for example inside a Google Colab GPU VM).
Heavy ML dependencies (`torch`, `transformers`, `onnxruntime`, `huggingface_hub`)
are imported lazily on first use so importing this module on a lightweight
Space never fails.
"""

from __future__ import annotations

import logging
import math
import re
from threading import Lock

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ..detector import DetectedBlock, DetectionResult, extract_regions_from_mask
from ..inpainter import _context_boxes
from ..ocr import (
    OCRReading,
    _is_common_ocr_char,
    _is_kana,
    _is_kanji,
)

logger = logging.getLogger(__name__)

# Detector models (same weights & thresholds as main/scripts/modal_detector_service.py)
_DETECTOR_REPO = "mayocream/comic-text-detector-onnx"
_DETECTOR_FILE = "comic-text-detector.onnx"
_DETECTOR_INPUT_SIZE = (1024, 1024)
_BLOCK_CONF_THRESHOLD = 0.4
_BLOCK_NMS_THRESHOLD = 0.35

_BUBBLE_MODEL_REPO = "ogkalu/comic-text-and-bubble-detector"
_BUBBLE_MODEL_FILE = "detector-v4-s_int8.onnx"
_BUBBLE_INPUT_SIZE = 640
_BUBBLE_LABEL = 0
_BUBBLE_CONF_THRESHOLD = 0.4

# OCR model (same weights as main/scripts/modal_ocr_service.py)
_OCR_MODEL_ID = "muscgab/manga-ocr-base-CPT"
_OCR_BATCH_SIZE = 16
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

# LaMa inpainting model (same weights & geometry as main/scripts/modal_inpaint_service.py)
_LAMA_REPO = "ogkalu/lama-manga-onnx-dynamic"
_LAMA_FILE = "lama-manga-dynamic.onnx"
_LAMA_MAX_SIDE = 1024
_LAMA_PAD_MOD = 8

_ASCII_TO_FULLWIDTH = str.maketrans(
    {code: code + 0xFEE0 for code in range(0x21, 0x7F)}
)

_ORT_DLLS_PRELOADED = False
_ORT_DLLS_LOCK = Lock()


def _create_ort_session(model_path: str, prefer_gpu: bool = True):
    """Create an ONNX Runtime session, preferring CUDA and falling back to CPU."""
    global _ORT_DLLS_PRELOADED
    import onnxruntime as ort

    if prefer_gpu:
        with _ORT_DLLS_LOCK:
            if not _ORT_DLLS_PRELOADED and hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception as e:
                    logger.debug("onnxruntime preload_dlls skipped: %s", e)
                _ORT_DLLS_PRELOADED = True

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    available = ort.get_available_providers()
    if prefer_gpu and "CUDAExecutionProvider" in available:
        try:
            session = ort.InferenceSession(
                model_path,
                sess_options=sess_options,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            if "CUDAExecutionProvider" in session.get_providers():
                return session
        except Exception as e:
            logger.warning(
                "CUDA ONNX session failed for %s (%s); falling back to CPU.",
                model_path,
                e,
            )

    return ort.InferenceSession(
        model_path,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )


def _post_process_ocr(text: str) -> str:
    """Match manga_ocr.ocr.post_process exactly."""
    text = "".join(text.split())
    text = text.replace("…", "...")
    text = re.sub("[・.]{2,}", lambda m: (m.end() - m.start()) * ".", text)
    try:
        import jaconv

        return jaconv.h2z(text, ascii=True, digit=True)
    except ImportError:
        return text.translate(_ASCII_TO_FULLWIDTH)


class LocalTextDetector:
    """Local GPU/CPU comic-text-detector + RT-DETR bubble detector (singleton)."""

    _instance: LocalTextDetector | None = None
    _init_lock = Lock()

    def __new__(cls) -> LocalTextDetector:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._session = None
            cls._instance._bubble_session = None
            cls._instance._infer_lock = Lock()
        return cls._instance

    def _ensure_loaded(self) -> None:
        if self._session is not None:
            return
        with self._init_lock:
            if self._session is not None:
                return
            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(repo_id=_DETECTOR_REPO, filename=_DETECTOR_FILE)
            self._session = _create_ort_session(model_path, prefer_gpu=True)
            logger.info(
                "Loaded local comic-text-detector (%s).",
                self._session.get_providers()[0],
            )
            try:
                bubble_path = hf_hub_download(
                    repo_id=_BUBBLE_MODEL_REPO, filename=_BUBBLE_MODEL_FILE
                )
                self._bubble_session = _create_ort_session(bubble_path, prefer_gpu=True)
                logger.info(
                    "Loaded local bubble detector (%s).",
                    self._bubble_session.get_providers()[0],
                )
            except Exception as e:
                logger.warning("Local bubble detector failed to load: %s", e)
                self._bubble_session = None

    def detect_layout(
        self,
        image: NDArray,
        text_threshold: float = 0.15,
        min_area: int = 30,
        padding: int = 5,
    ) -> DetectionResult:
        self._ensure_loaded()
        threshold = max(0.0, min(1.0, float(text_threshold)))
        orig_h, orig_w = image.shape[:2]

        in_w, in_h = _DETECTOR_INPUT_SIZE
        ratio = min(in_w / float(orig_w), in_h / float(orig_h))
        new_w = max(1, min(in_w, int(round(orig_w * ratio))))
        new_h = max(1, min(in_h, int(round(orig_h * ratio))))
        interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_LINEAR
        canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = cv2.resize(image, (new_w, new_h), interpolation=interp)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None]

        with self._infer_lock:
            names = [o.name for o in self._session.get_outputs()]
            outputs = dict(
                zip(
                    names,
                    self._session.run(
                        None, {self._session.get_inputs()[0].name: blob}
                    ),
                )
            )
            bubbles = self._detect_bubbles_locked(image)

        seg = np.asarray(outputs.get("seg"), dtype=np.float32).squeeze()
        if seg.ndim == 3:
            seg = seg[0]
        if seg.ndim == 2 and seg.size:
            if float(seg.max()) > 1.0:
                seg = seg / float(seg.max())
            seg = cv2.resize(
                seg[:new_h, :new_w], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
            )
            text_mask = (seg > threshold).astype(np.uint8) * 255
        else:
            text_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

        blocks: list[DetectedBlock] = []
        blk = outputs.get("blk")
        if blk is not None:
            arr = np.asarray(blk, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[0]
            if arr.ndim == 2 and arr.shape[1] >= 6 and arr.shape[0]:
                scores = arr[:, 4] * arr[:, 5:].max(axis=1)
                keep = scores > _BLOCK_CONF_THRESHOLD
                arr, scores = arr[keep], scores[keep]
                rects = [
                    [float(cx - bw / 2.0), float(cy - bh / 2.0), float(bw), float(bh)]
                    for cx, cy, bw, bh in arr[:, :4]
                ]
                picked = (
                    cv2.dnn.NMSBoxes(
                        rects,
                        scores.tolist(),
                        _BLOCK_CONF_THRESHOLD,
                        _BLOCK_NMS_THRESHOLD,
                    )
                    if rects
                    else []
                )
                scale = 1.0 / max(ratio, 1e-6)
                for idx in np.asarray(picked).reshape(-1):
                    x, y, bw, bh = rects[int(idx)]
                    x1 = int(np.clip(round(x * scale), 0, orig_w))
                    y1 = int(np.clip(round(y * scale), 0, orig_h))
                    x2 = int(np.clip(round((x + bw) * scale), 0, orig_w))
                    y2 = int(np.clip(round((y + bh) * scale), 0, orig_h))
                    if x2 - x1 >= 4 and y2 - y1 >= 4:
                        blocks.append(
                            DetectedBlock(x1, y1, x2, y2, float(scores[int(idx)]))
                        )

        regions = extract_regions_from_mask(
            image, text_mask, min_area=min_area, padding=padding
        )
        logger.debug(
            "Detected %d mask regions, %d text blocks and %d balloons locally.",
            len(regions),
            len(blocks),
            len(bubbles),
        )
        return DetectionResult(
            regions=regions, text_mask=text_mask, blocks=blocks, bubbles=bubbles
        )

    def _detect_bubbles_locked(self, image: NDArray) -> list[DetectedBlock]:
        if self._bubble_session is None:
            return []
        try:
            orig_h, orig_w = image.shape[:2]
            size = _BUBBLE_INPUT_SIZE
            rgb = cv2.cvtColor(
                cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None]
            labels, boxes, scores = self._bubble_session.run(
                None,
                {
                    "images": blob,
                    "orig_target_sizes": np.array([[orig_w, orig_h]], dtype=np.int64),
                },
            )[:3]
            labels = np.asarray(labels).reshape(-1)
            scores = np.asarray(scores).reshape(-1)
            boxes = np.asarray(boxes).reshape(-1, 4)
        except Exception as e:
            logger.warning("Local bubble detection failed: %s", e)
            return []

        bubbles: list[DetectedBlock] = []
        for label, box, score in zip(labels, boxes, scores):
            if int(label) != _BUBBLE_LABEL or float(score) < _BUBBLE_CONF_THRESHOLD:
                continue
            x1, y1, x2, y2 = (float(v) for v in box)
            x1, x2 = max(0.0, x1), min(float(orig_w), x2)
            y1, y2 = max(0.0, y1), min(float(orig_h), y2)
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                bubbles.append(
                    DetectedBlock(int(x1), int(y1), int(x2), int(y2), float(score))
                )
        return bubbles


class LocalOCREngine:
    """Local GPU/CPU manga-ocr engine with batched inference (singleton)."""

    _instance: LocalOCREngine | None = None
    _init_lock = Lock()

    def __new__(cls) -> LocalOCREngine:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
            cls._instance._feature_extractor = None
            cls._instance._tokenizer = None
            cls._instance._device = None
            cls._instance._special_ids = set()
            cls._instance._infer_lock = Lock()
        return cls._instance

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._init_lock:
            if self._model is not None:
                return
            import torch
            from transformers import (
                AutoImageProcessor,
                AutoTokenizer,
                VisionEncoderDecoderModel,
            )

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            feature_extractor = AutoImageProcessor.from_pretrained(_OCR_MODEL_ID)
            tokenizer = AutoTokenizer.from_pretrained(_OCR_MODEL_ID)
            # manga-ocr-base-CPT ships model.safetensors (no pytorch_model.bin).
            model = VisionEncoderDecoderModel.from_pretrained(
                _OCR_MODEL_ID, use_safetensors=True
            )
            model.to(device)
            model.eval()

            self._feature_extractor = feature_extractor
            self._tokenizer = tokenizer
            self._model = model
            self._device = device
            self._special_ids = set(tokenizer.all_special_ids)
            logger.info("Loaded local manga-ocr on %s.", device)

    def extract_text(self, image: NDArray, region_mask: NDArray | None = None) -> str:
        return self.extract_reading(image, region_mask).text

    def extract_reading(
        self, image: NDArray, region_mask: NDArray | None = None
    ) -> OCRReading:
        return self.extract_readings_batch([(image, region_mask)])[0]

    def extract_readings_batch(
        self, items: list[tuple[NDArray, NDArray | None]]
    ) -> list[OCRReading]:
        """Extract readings for many crops in batched GPU forward passes."""
        if not items:
            return []
        self._ensure_loaded()

        crops = [self._crop_with_mask(img, mask) for img, mask in items]
        base_readings = self._run_manga_ocr_batch(crops)

        refine_indices: list[int] = []
        variant_crops: list[NDArray] = []
        variant_slices: list[tuple[int, int]] = []
        for idx, (crop, base) in enumerate(zip(crops, base_readings)):
            area = crop.shape[0] * crop.shape[1]
            if not base.text or area >= 50000 or self._is_noisy_text(base.text):
                variants = self._build_preprocess_variants(crop)
                start = len(variant_crops)
                variant_crops.extend(variants)
                variant_slices.append((start, len(variant_crops)))
                refine_indices.append(idx)

        if not refine_indices:
            return base_readings

        variant_readings = self._run_manga_ocr_batch(variant_crops)
        results = list(base_readings)
        for idx, (start, end) in zip(refine_indices, variant_slices):
            candidates = [
                r
                for r in [base_readings[idx], *variant_readings[start:end]]
                if r.text
            ]
            if not candidates:
                results[idx] = OCRReading("")
            else:
                results[idx] = max(candidates, key=lambda r: self._score_candidate(r.text))
        return results

    def _run_manga_ocr_batch(self, images: list[NDArray]) -> list[OCRReading]:
        if not images:
            return []
        import torch

        readings: list[OCRReading] = []
        eos_id = self._tokenizer.eos_token_id
        for start in range(0, len(images), _OCR_BATCH_SIZE):
            chunk = images[start : start + _OCR_BATCH_SIZE]
            pil_images = [
                Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                .convert("L")
                .convert("RGB")
                for img in chunk
            ]
            try:
                pixel_values = self._feature_extractor(
                    pil_images, return_tensors="pt"
                ).pixel_values.to(self._device)
                with self._infer_lock, torch.inference_mode():
                    out = self._model.generate(
                        pixel_values,
                        max_length=300,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
                    log_probs = self._model.compute_transition_scores(
                        out.sequences,
                        out.scores,
                        getattr(out, "beam_indices", None),
                        normalize_logits=True,
                    )
                sequences = out.sequences.cpu()
                log_probs_cpu = log_probs.cpu()
                gen_len = log_probs_cpu.shape[1]

                for idx in range(len(chunk)):
                    seq = sequences[idx]
                    text = _post_process_ocr(
                        self._tokenizer.decode(seq, skip_special_tokens=True)
                    ).strip()
                    generated = seq[-gen_len:].tolist()
                    scores = log_probs_cpu[idx].tolist()
                    probs: list[float] = []
                    for token, score in zip(generated, scores):
                        if eos_id is not None and token == eos_id:
                            break
                        if token in self._special_ids:
                            continue
                        if math.isfinite(score):
                            probs.append(math.exp(float(score)))
                    if probs:
                        readings.append(
                            OCRReading(
                                text=text,
                                confidence=sum(probs) / len(probs),
                                min_confidence=min(probs),
                            )
                        )
                    else:
                        readings.append(OCRReading(text=text))
            except Exception as e:
                logger.warning("Local manga-ocr batch failed: %s", e)
                readings.extend(OCRReading("", error=str(e)) for _ in chunk)
        return readings

    @staticmethod
    def _crop_with_mask(image: NDArray, region_mask: NDArray | None) -> NDArray:
        if region_mask is None or region_mask.shape[:2] != image.shape[:2]:
            return image

        if region_mask.max() > 1:
            _, binary = cv2.threshold(region_mask, 127, 255, cv2.THRESH_BINARY)
        else:
            binary = (region_mask > 0).astype(np.uint8) * 255

        if cv2.countNonZero(binary) < 20:
            return image

        x, y, w, h = cv2.boundingRect(binary)
        pad_x = max(8, int(w * 0.35))
        pad_y = max(8, int(h * 0.45))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(image.shape[1], x + w + pad_x)
        y2 = min(image.shape[0], y + h + pad_y)
        return image[y1:y2, x1:x2].copy()

    @staticmethod
    def _is_noisy_text(text: str) -> bool:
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

    @staticmethod
    def _score_candidate(text: str) -> float:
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
        for token in _COMMON_JP_PATTERNS:
            score += t.count(token) * 1.7
        repeated = len(re.findall(r"(.)\1{4,}", t))
        score -= repeated * 2.5
        if "。" in t or "、" in t:
            score += 1.0
        if len(t) < 2:
            score -= 2.0
        return score

    @staticmethod
    def _build_preprocess_variants(image: NDArray) -> list[NDArray]:
        variants: list[NDArray] = []
        variants.append(cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        variants.append(cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR))
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR))
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        variants.append(cv2.filter2D(image, -1, kernel))
        return variants


class LocalInpainter:
    """Local GPU/CPU LaMa ONNX inpainter (singleton)."""

    _instance: LocalInpainter | None = None
    _init_lock = Lock()

    def __new__(cls) -> LocalInpainter:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._session = None
            cls._instance._infer_lock = Lock()
        return cls._instance

    def _ensure_loaded(self) -> None:
        if self._session is not None:
            return
        with self._init_lock:
            if self._session is not None:
                return
            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(repo_id=_LAMA_REPO, filename=_LAMA_FILE)
            self._session = _create_ort_session(model_path, prefer_gpu=True)
            logger.info(
                "Loaded local LaMa inpainter (%s).",
                self._session.get_providers()[0],
            )

    def inpaint(self, image: NDArray, mask: NDArray) -> NDArray | None:
        boxes = _context_boxes(mask, image.shape[:2])
        if not boxes:
            return None
        try:
            self._ensure_loaded()
            result = image.copy()
            for x1, y1, x2, y2 in boxes:
                patch = self._inpaint_one(image[y1:y2, x1:x2], mask[y1:y2, x1:x2])
                keep = mask[y1:y2, x1:x2] > 0
                result[y1:y2, x1:x2][keep] = patch[keep]
            logger.debug("Local LaMa rebuilt %d lettering area(s).", len(boxes))
            return result
        except Exception as e:
            logger.warning("Local LaMa inpainting failed, keeping OpenCV erase: %s", e)
            return None

    def _inpaint_one(self, crop: NDArray, mask: NDArray) -> NDArray:
        h, w = mask.shape
        scale = min(1.0, _LAMA_MAX_SIDE / max(h, w))
        if scale < 1.0:
            size = (max(1, int(w * scale)), max(1, int(h * scale)))
            small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
            small_mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        else:
            small, small_mask = crop, mask
        sh, sw = small_mask.shape
        pad_h, pad_w = (-sh) % _LAMA_PAD_MOD, (-sw) % _LAMA_PAD_MOD
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="symmetric")
        padded_mask = np.pad(small_mask, ((0, pad_h), (0, pad_w)), mode="symmetric")

        image_in = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        mask_in = (padded_mask > 127).astype(np.float32)[None, None]
        with self._infer_lock:
            inputs = self._session.get_inputs()
            out = self._session.run(
                None, {inputs[0].name: image_in, inputs[1].name: mask_in}
            )[0]
        out = np.clip(out[0].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(out[:sh, :sw], cv2.COLOR_RGB2BGR)
        if scale < 1.0:
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
        keep = (mask > 127)[..., None]
        return np.where(keep, out, crop)


def preload_models() -> dict[str, str]:
    """Load detector, OCR and LaMa into memory once and return active devices."""
    detector = LocalTextDetector()
    detector._ensure_loaded()
    ocr = LocalOCREngine()
    ocr._ensure_loaded()
    inpainter = LocalInpainter()
    inpainter._ensure_loaded()
    return {
        "detector": detector._session.get_providers()[0],
        "bubbles": (
            detector._bubble_session.get_providers()[0]
            if detector._bubble_session is not None
            else "unavailable"
        ),
        "ocr": str(ocr._device),
        "lama": inpainter._session.get_providers()[0],
    }
