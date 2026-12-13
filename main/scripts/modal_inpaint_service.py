"""
Modal service for LaMa inpainting (erasing lettering drawn over the art).

Deploy with:
    modal deploy modal_inpaint_service.py

This creates a remotely-hosted CPU service that runs the manga-tuned LaMa
ONNX model used by comic-translate (`ogkalu/lama-manga-onnx-dynamic`,
Apache-2.0). The local client calls it via:
`modal.Cls.from_name("manga-inpaint-service", "LamaInpaintService")`.
"""

from __future__ import annotations

import modal

_MODEL_REPO = "ogkalu/lama-manga-onnx-dynamic"
_MODEL_FILE = "lama-manga-dynamic.onnx"
_MODEL_DIR = "/models"
# Longest crop side the model sees; bigger crops are scaled down and the
# result scaled back up (only the masked pixels are used).
_MAX_SIDE = 1024
# The network downsamples by 8.
_PAD_MOD = 8


def _download_model() -> None:
    from huggingface_hub import hf_hub_download

    hf_hub_download(repo_id=_MODEL_REPO, filename=_MODEL_FILE, local_dir=_MODEL_DIR)


app = modal.App("manga-inpaint-service")

inpaint_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "huggingface_hub>=0.26",
        "numpy>=1.26",
        "onnxruntime>=1.17",
        "opencv-python-headless>=4.9",
    )
    # Bake the 206 MB model into the image so a cold start does not fetch it.
    .run_function(_download_model)
)


@app.cls(
    image=inpaint_image,
    cpu=2,
    memory=4096,
    scaledown_window=120,
    timeout=300,
)
class LamaInpaintService:
    """
    Runs LaMa ONNX inference on Modal CPU.

    The model is loaded once per container start via @modal.enter().
    """

    @modal.enter()
    def load_model(self) -> None:
        import onnxruntime as ort

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            f"{_MODEL_DIR}/{_MODEL_FILE}",
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

    @modal.method()
    def inpaint(self, items: list[tuple[bytes, bytes]]) -> list[bytes]:
        """
        Inpaint image crops.

        Args:
            items: (crop PNG, mask PNG) pairs. The crop is BGR, the mask is
                single channel with 255 where pixels must be rebuilt.

        Returns:
            One PNG per item, the crop with its masked pixels rebuilt (b"" for
            an item that could not be decoded).
        """
        import cv2
        import numpy as np

        outputs: list[bytes] = []
        for crop_bytes, mask_bytes in items:
            crop = cv2.imdecode(np.frombuffer(crop_bytes, np.uint8), cv2.IMREAD_COLOR)
            mask = cv2.imdecode(np.frombuffer(mask_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
            if crop is None or mask is None or crop.shape[:2] != mask.shape[:2]:
                outputs.append(b"")
                continue
            ok, encoded = cv2.imencode(".png", self._inpaint_one(crop, mask))
            outputs.append(encoded.tobytes() if ok else b"")
        return outputs

    def _inpaint_one(self, crop, mask):
        import cv2
        import numpy as np

        h, w = mask.shape
        scale = min(1.0, _MAX_SIDE / max(h, w))
        if scale < 1.0:
            size = (max(1, int(w * scale)), max(1, int(h * scale)))
            small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
            small_mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        else:
            small, small_mask = crop, mask
        sh, sw = small_mask.shape
        pad_h, pad_w = (-sh) % _PAD_MOD, (-sw) % _PAD_MOD
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="symmetric")
        padded_mask = np.pad(small_mask, ((0, pad_h), (0, pad_w)), mode="symmetric")

        image_in = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        mask_in = (padded_mask > 127).astype(np.float32)[None, None]
        inputs = self.session.get_inputs()
        out = self.session.run(
            None, {inputs[0].name: image_in, inputs[1].name: mask_in}
        )[0]
        out = np.clip(out[0].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(out[:sh, :sw], cv2.COLOR_RGB2BGR)
        if scale < 1.0:
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
        keep = (mask > 127)[..., None]
        return np.where(keep, out, crop)
