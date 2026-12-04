"""Defect tool with tiny generated ONNX models (classifier and segmentation)."""
import io

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402
from PIL import Image  # noqa: E402

from forgemind.agent.defect_tool import DefectDetector  # noqa: E402


def _png() -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _save(path, nodes, inits, out_shape):
    graph = helper.make_graph(
        nodes, "g", [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 200, 200])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, out_shape)], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8                                   # readable by any recent onnxruntime
    onnx.save(model, str(path))


def test_classifier_model(tmp_path):
    bias = np.zeros(6, dtype=np.float32)
    bias[4] = 5.0                                          # force "rolled-in_scale"
    _save(tmp_path / "cls.onnx",
          [helper.make_node("GlobalAveragePool", ["image"], ["p"]),
           helper.make_node("Flatten", ["p"], ["f"]),
           helper.make_node("Gemm", ["f", "W", "B"], ["out"])],
          [numpy_helper.from_array(np.zeros((3, 6), np.float32), "W"), numpy_helper.from_array(bias, "B")],
          [1, 6])
    r = DefectDetector(tmp_path / "cls.onnx").predict(_png())
    assert r.label == "rolled-in_scale" and r.confidence > 0.9 and r.area_pct is None


def test_segmentation_model_with_background(tmp_path, monkeypatch):
    monkeypatch.setenv("FM_DEFECT_LABELS", "crazing,inclusion,patches,pitted_surface,rolled-in_scale,scratches")
    bias = np.zeros(7, dtype=np.float32)
    bias[6] = 5.0                                          # channel 6 = "scratches" (0 = background)
    _save(tmp_path / "seg.onnx",
          [helper.make_node("Conv", ["image", "W", "B"], ["out"], kernel_shape=[1, 1])],
          [numpy_helper.from_array(np.zeros((7, 3, 1, 1), np.float32), "W"), numpy_helper.from_array(bias, "B")],
          [1, 7, 200, 200])
    r = DefectDetector(tmp_path / "seg.onnx").predict(_png())
    assert r.label == "scratches" and r.area_pct == pytest.approx(100.0)


def test_missing_model_is_unavailable(tmp_path):
    d = DefectDetector(tmp_path / "none.onnx")
    assert not d.available and d.predict(_png()) is None
