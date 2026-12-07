"""detect_defect: the v1 surface-defect tool (optional ONNX model, or a label the user picked)."""
from __future__ import annotations

import base64
import binascii

from forgemind.agent.defect_tool import NEU_LABELS, DefectResult, defect_query, open_image
from forgemind.tools.context import ToolContext, ToolError
from forgemind.tools.schemas import DefectInput, DefectOutput

MAX_IMAGE_BYTES = 5 * 1024 * 1024       # same limit as POST /ask/image


def _labels(ctx: ToolContext) -> list[str]:
    det = ctx.fm.detector
    return list(det.labels) if det is not None else list(NEU_LABELS)


def _out(ctx: ToolContext, res: DefectResult | None, available: bool) -> DefectOutput:
    if res is None:
        return DefectOutput(available=available, label=None, confidence=None, area_pct=None, source=None,
                            query_hint=None, known_labels=_labels(ctx))
    d = res.to_dict()
    hint = None if res.label == "no_defect" else defect_query(res.label)
    return DefectOutput(available=available, label=d["label"], confidence=d["confidence"], area_pct=d["area_pct"],
                        source=d["source"], query_hint=hint, known_labels=_labels(ctx))


def detect_defect(ctx: ToolContext, inp: DefectInput) -> DefectOutput:
    det = ctx.fm.detector
    available = bool(det is not None and det.available)
    if inp.image_b64 and available:
        if len(inp.image_b64) > MAX_IMAGE_BYTES * 4 // 3 + 4:
            raise ToolError("image larger than 5 MB")
        try:
            data = base64.b64decode(inp.image_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ToolError("image_b64 is not valid base64") from exc
        try:
            open_image(data)                       # type, emptiness and pixel-count checks
            res = det.predict(data)
        except ValueError as exc:
            raise ToolError(f"not a usable image: {exc}") from exc
        return _out(ctx, res, available)
    if inp.defect_label:
        label = inp.defect_label.strip().lower().replace(" ", "_")
        if label not in _labels(ctx):
            raise ToolError(f"unknown defect label '{inp.defect_label}'; known: {', '.join(_labels(ctx))}")
        return _out(ctx, DefectResult(label, 1.0, source="manual"), available)
    if inp.image_b64:                               # an image but no model installed
        return _out(ctx, None, available=False)
    raise ToolError("give image_b64 or defect_label")
