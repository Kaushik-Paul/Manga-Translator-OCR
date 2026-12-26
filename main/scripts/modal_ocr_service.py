"""
Modal service for manga-ocr inference on CPU workers.

Deploy with:
    modal deploy modal_ocr_service.py

The app calls it via:
`modal.Cls.from_name("manga-ocr-service", "MangaOCRCPU")`.
"""

from __future__ import annotations

import modal

app = modal.App("manga-ocr-service")

_OCR_MODEL_ID = "muscgab/manga-ocr-base-CPT"

# Build a container image with all dependencies manga-ocr needs.
manga_ocr_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "manga-ocr>=0.1.12",
        "Pillow>=10.0",
        "opencv-python-headless>=4.9",
        "safetensors>=0.4",
    )
)


_MODAL_SECRETS = [modal.Secret.from_name("huggingface-secret")]


@app.cls(
    cpu=2,
    memory=8192,
    image=manga_ocr_image,
    secrets=_MODAL_SECRETS,
    scaledown_window=120,  # Keep warm for 2 min after last call
    timeout=300,  # 5 min max per call
)
class MangaOCRCPU:
    """
    Runs manga-ocr inference on Modal CPU workers.

    The model is loaded once when the container starts via @modal.enter(),
    and reused across all subsequent calls.
    """

    @modal.enter()
    def load_model(self) -> None:
        from manga_ocr import MangaOcr

        self.model = MangaOcr(
            pretrained_model_name_or_path=_OCR_MODEL_ID,
            force_cpu=True,
        )

    @modal.method()
    def ocr(self, image_bytes: bytes) -> str:
        """
        Run manga-ocr on a PNG/JPEG image.

        Args:
            image_bytes: Raw image bytes (PNG or JPEG encoded).

        Returns:
            Extracted text string.
        """
        import io

        from PIL import Image

        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        try:
            text = self.model(pil_image)
            return text.strip()
        except Exception as e:
            print(f"manga-ocr inference failed: {e}")
            return ""

    @modal.method()
    def ocr_scored(self, image_bytes: bytes) -> dict:
        """
        Run manga-ocr and also say how sure the decoder was.

        Returns {"text": str, "confidence": float | None, "min_confidence":
        float | None}: the mean and the lowest probability of the generated
        tokens. Stylised lettering that the model cannot read comes out as
        plausible kana with low token probabilities. The confidences are None
        when scoring fails; the text is then the plain `ocr` result.
        """
        import io
        import math

        import torch
        from manga_ocr.ocr import post_process
        from PIL import Image

        pil_image = Image.open(io.BytesIO(image_bytes)).convert("L").convert("RGB")
        mocr = self.model
        try:
            pixels = mocr._preprocess(pil_image)
            with torch.no_grad():
                out = mocr.model.generate(
                    pixels[None].to(mocr.model.device),
                    max_length=300,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
                log_probs = mocr.model.compute_transition_scores(
                    out.sequences,
                    out.scores,
                    getattr(out, "beam_indices", None),
                    normalize_logits=True,
                )[0]
            sequence = out.sequences[0].cpu()
            text = post_process(mocr.tokenizer.decode(sequence, skip_special_tokens=True))
            special = set(mocr.tokenizer.all_special_ids)
            eos_id = mocr.tokenizer.eos_token_id
            # Transition scores cover the tokens after the decoder start token.
            generated = sequence[-len(log_probs):].tolist()
            probs: list[float] = []
            for token, score in zip(generated, log_probs.cpu().tolist()):
                if eos_id is not None and token == eos_id:
                    break
                if token in special:
                    continue
                if math.isfinite(score):
                    probs.append(math.exp(float(score)))
            if not probs:
                return {"text": text.strip(), "confidence": None, "min_confidence": None}
            return {
                "text": text.strip(),
                "confidence": sum(probs) / len(probs),
                "min_confidence": min(probs),
            }
        except Exception as e:
            print(f"manga-ocr scored inference failed, using plain OCR: {e}")
            try:
                text = mocr(pil_image).strip()
            except Exception as inner:
                print(f"manga-ocr inference failed: {inner}")
                text = ""
            return {"text": text, "confidence": None, "min_confidence": None}
