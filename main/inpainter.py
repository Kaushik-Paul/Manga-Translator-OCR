"""
LaMa inpainting of lettering drawn over the art, run on Modal.

The manga-tuned LaMa ONNX model (as in comic-translate) runs in the Modal
service defined in `main/scripts/modal_inpaint_service.py`. OpenCV's Telea
inpainting cannot rebuild art under thick lettering and leaves white patches
or smears; LaMa continues the lines, screentone and shading around it.
"""

from __future__ import annotations

import logging
from threading import Lock

import cv2
import numpy as np
from numpy.typing import NDArray

from .config import settings

logger = logging.getLogger(__name__)

_MODAL_INPAINT_APP = "manga-inpaint-service"
_MODAL_INPAINT_CLASS = "LamaInpaintService"

# Context around each masked area that the model sees, as a share of the
# area's longest side (at least _MIN_CONTEXT px).
_CONTEXT_SHARE = 0.5
_MIN_CONTEXT = 32


class ModalInpainter:
    """Client for the LaMa Modal service. Singleton: one Modal handle."""

    _instance: ModalInpainter | None = None
    _modal_inpainter = None
    _modal_lock = Lock()

    def __new__(cls) -> ModalInpainter:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _ensure_modal(self) -> None:
        if self._modal_inpainter is not None:
            return
        with self._modal_lock:
            if self._modal_inpainter is not None:
                return
            import modal

            logger.debug("Connecting to Modal LaMa inpaint service...")
            InpaintCls = modal.Cls.from_name(_MODAL_INPAINT_APP, _MODAL_INPAINT_CLASS)
            self._modal_inpainter = InpaintCls()

    def inpaint(self, image: NDArray, mask: NDArray) -> NDArray | None:
        """Rebuild the masked pixels of a page.

        Each masked area is sent with some context around it, all in one Modal
        call. Returns a copy of the page with the masked pixels rebuilt, or
        None when the service fails (the caller keeps its own erase).
        """
        boxes = _context_boxes(mask, image.shape[:2])
        if not boxes:
            return None
        items: list[tuple[bytes, bytes]] = []
        for x1, y1, x2, y2 in boxes:
            ok_crop, crop = cv2.imencode(".png", image[y1:y2, x1:x2])
            ok_mask, crop_mask = cv2.imencode(".png", mask[y1:y2, x1:x2])
            if not (ok_crop and ok_mask):
                return None
            items.append((crop.tobytes(), crop_mask.tobytes()))
        try:
            self._ensure_modal()
            outputs = self._modal_inpainter.inpaint.remote(items)
        except Exception as e:
            logger.warning("LaMa inpainting failed, keeping the OpenCV erase: %s", e)
            return None

        result = image.copy()
        for (x1, y1, x2, y2), payload in zip(boxes, outputs):
            if not payload:
                return None
            patch = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if patch is None or patch.shape[:2] != (y2 - y1, x2 - x1):
                return None
            keep = mask[y1:y2, x1:x2] > 0
            result[y1:y2, x1:x2][keep] = patch[keep]
        logger.debug("LaMa rebuilt %d lettering area(s).", len(boxes))
        return result


def _context_boxes(
    mask: NDArray, shape: tuple[int, int]
) -> list[tuple[int, int, int, int]]:
    """One crop box (x1, y1, x2, y2) per masked area, with context around it.

    Areas whose boxes overlap share one crop.
    """
    page_h, page_w = shape
    count, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    boxes: list[list[int]] = []
    for i in range(1, count):
        x, y, w, h = (int(v) for v in stats[i, :4])
        margin = max(_MIN_CONTEXT, int(max(w, h) * _CONTEXT_SHARE))
        boxes.append(
            [max(0, x - margin), max(0, y - margin), min(page_w, x + w + margin), min(page_h, y + h + margin)]
        )
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return [tuple(b) for b in boxes]


def get_inpainter():
    """Return the configured LaMa inpainter (Modal by default, or local GPU/CPU)."""
    if settings.model_backend == "local":
        from .colab.local_models import LocalInpainter

        return LocalInpainter()
    return ModalInpainter()
