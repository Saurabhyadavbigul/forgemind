"""Defect detection tool: wraps the surface-defect model from the Kaggle project.

Export the trained model once from the notebook:
    torch.onnx.export(model.eval(), torch.randn(1, 3, 200, 200), "models/defect_model.onnx",
                      input_names=["image"], output_names=["out"], dynamic_axes={"image": {0: "b"}})
ONNX Runtime then runs it on CPU without installing PyTorch in production.

Both model types are supported:
- classifier:   output (1, C)        -> softmax -> label
- segmentation: output (1, C, H, W)  -> predicted class per pixel -> the defect
                class covering the most pixels (background ignored) + its area %

Set the class names to match training with FM_DEFECT_LABELS (comma-separated,
background first for segmentation models). Default = NEU-DET classes.
If no model file exists the tool reports itself unavailable and the UI asks the
engineer to pick the defect type manually, so the rest of the pipeline still works.
"""
from __future__ import annotations

import io
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

MAX_IMAGE_PIXELS = 25_000_000          # ~5000x5000; NEU-DET images are 200x200
NEU_LABELS = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

DEFECT_QUERIES = {
    "crazing": "crazing fine surface cracks cause and corrective action",
    "inclusion": "inclusion non-metallic particles defect action",
    "patches": "patches surface defect descaling action",
    "pitted_surface": "pitted surface pits defect cause action",
    "rolled-in_scale": "rolled-in scale defect descaler corrective action",
    "scratches": "scratches defect guides table rolls action",
}


@dataclass(slots=True)
class DefectResult:
    label: str
    confidence: float
    area_pct: float | None = None
    source: str = "model"          # "model" | "manual"

    def to_dict(self) -> dict:
        return {"label": self.label, "confidence": round(self.confidence, 3),
                "area_pct": None if self.area_pct is None else round(self.area_pct, 2), "source": self.source}


def defect_query(label: str) -> str:
    return DEFECT_QUERIES.get(label, f"{label.replace('_', ' ')} surface defect cause and corrective action")


class DefectDetector:
    def __init__(self, model_path: Path, input_size: int = 200):
        self.model_path = model_path
        self.input_size = input_size
        env_labels = os.environ.get("FM_DEFECT_LABELS")
        self.labels = [s.strip() for s in env_labels.split(",")] if env_labels else NEU_LABELS
        self.session = None
        if model_path.exists():
            try:
                import onnxruntime as ort

                self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
                self.input_name = self.session.get_inputs()[0].name
                log.info("Loaded defect model %s", model_path)
            except Exception as exc:
                log.warning("Could not load defect model (%s); tool disabled", exc)

    @property
    def available(self) -> bool:
        return self.session is not None

    def _preprocess(self, image_bytes: bytes) -> np.ndarray:
        img = open_image(image_bytes).convert("RGB").resize((self.input_size, self.input_size))
        x = np.asarray(img, dtype=np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return x.transpose(2, 0, 1)[None]                     # (1, 3, H, W)

    def predict(self, image_bytes: bytes) -> DefectResult | None:
        if not self.available:
            return None
        out = self.session.run(None, {self.input_name: self._preprocess(image_bytes)})[0]
        if out.ndim == 2:                                      # classifier
            p = _softmax(out[0])
            i = int(p.argmax())
            return DefectResult(self.labels[i], float(p[i]))
        if out.ndim == 4:                                      # segmentation
            probs = _softmax(out[0], axis=0)                   # (C, H, W)
            pred = probs.argmax(axis=0)
            has_bg = probs.shape[0] == len(self.labels) + 1
            counts = np.bincount(pred.ravel(), minlength=probs.shape[0]).astype(np.float64)
            if has_bg:
                counts[0] = 0
            c = int(counts.argmax())
            if counts[c] == 0:
                return DefectResult("no_defect", float(probs[0].mean()), 0.0)
            mask = pred == c
            label = self.labels[c - 1] if has_bg else self.labels[c]
            return DefectResult(label, float(probs[c][mask].mean()), 100.0 * mask.mean())
        raise ValueError(f"Unexpected model output shape {out.shape}")


def open_image(image_bytes: bytes):
    """Open an upload safely. ValueError for empty, non-image, corrupt or huge (decompression bomb)
    files; the pixel count is read from the header, before the image is decoded."""
    from PIL import Image, UnidentifiedImageError

    if not image_bytes:
        raise ValueError("empty file")
    try:
        img = Image.open(io.BytesIO(image_bytes))
        if img.width * img.height > MAX_IMAGE_PIXELS:
            raise ValueError(f"image too large ({img.width}x{img.height} pixels)")
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"not a readable image: {exc}") from exc
    return img


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)
