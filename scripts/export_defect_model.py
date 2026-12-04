"""Export the trained PyTorch defect model (from the Kaggle notebook) to ONNX.

Run this inside the notebook environment where the model class is defined:

    from export_defect_model import export
    export(model, "models/defect_model.onnx", input_size=200)

Then copy models/defect_model.onnx into the ForgeMind repo and set
FM_DEFECT_LABELS in .env to the class names in training order
(put "background" first if it is a segmentation model with a background class).
"""
from __future__ import annotations

from pathlib import Path


def export(model, out_path: str = "models/defect_model.onnx", input_size: int = 200) -> Path:
    import torch

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval().cpu()
    dummy = torch.randn(1, 3, input_size, input_size)
    torch.onnx.export(model, dummy, str(out), input_names=["image"], output_names=["out"],
                      dynamic_axes={"image": {0: "batch"}, "out": {0: "batch"}}, opset_version=17)
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out
