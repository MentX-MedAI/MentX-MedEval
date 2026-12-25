"""Benchmark 2: MedSG-Bench cross-image grounding (official full 9,630q, T1-T8).

Aligned with official Yuejingkun/MedSG-Bench (`eval/MedSG_Bench.py`):
  - Supports model-native `PROMPT_TEMPLATE` suffixes (`official` / `format_qwen_2_5`,
    `qwen_vl`, `qwen_bbox2d`, `internvl2`, `json_1000`, `pixel_box`) and model presets.
  - Parses `(x1,y1),(x2,y2)`, `[x1,y1,x2,y2]`, `<|box_start|>...<|box_end|>`,
    `<box>[[x1,y1,x2,y2]]</box>`, and `{"bbox_2d": [...]}`.
  - Reports `mIoU`, `Acc@0.3`, `Acc@0.5`, `Acc@0.7`,
    using a single preselected coordinate system.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from ..io import LoadedTask
from ..parsing import CODE_FENCE, iou, parse_json_document, strip_thinking, valid_box

# Aligned verbatim with official MedSG-Bench eval/MedSG_Bench.py + model-native extensions
PROMPT_TEMPLATES: dict[str, str] = {
    "official": (
        "Output only the coordinates. Format: (x1,y1),(x2,y2). "
        "Strictly follow this format. Output only the coordinates. No additional text or explanation."
    ),
    "qwen_vl": (
        "Format: <|box_start|>(x1,y1),(x2,y2)<|box_end|>. "
        "Strictly follow this format. Output only the coordinates. No additional text or explanation."
    ),
    "qwen_bbox2d": (
        'Respond with ONLY a JSON array containing one object: [{"bbox_2d": [xmin, ymin, xmax, ymax]}] '
        "normalized to 0-1000. No additional text or explanation."
    ),
    "internvl2": "Format:<box>[[x1,y1,x2,y2]]</box>.",
    "json_1000": (
        "Respond with ONLY a JSON array of four integers [xmin, ymin, xmax, ymax] "
        "normalized to 0-1000. No additional text or explanation."
    ),
    "pixel_box": "Answer with the bounding box [x_min, y_min, x_max, y_max] in pixel values.",
}

# Default (prompt_style, coord_mode) presets per model family
MODEL_PRESETS: dict[str, tuple[str, str]] = {
    "qwen3.5": ("official", "norm1000"),
    "qwen3": ("official", "norm1000"),
    "qwen2.5": ("official", "pixel"),
    "mentx-medground": ("official", "norm1000"),
    "sage-med": ("official", "norm1000"),
    "lingsante": ("official", "norm1000"),
    "internvl": ("internvl2", "norm1000"),
    "kimi": ("json_1000", "norm1000"),
}


def resolve_medsg_preset(model_name: str, prompt_style: str = "auto", coord_mode: str = "auto") -> tuple[str, str]:
    """Resolve (prompt_style, coord_mode) from model name when set to 'auto'."""
    low = (model_name or "").lower()
    default_style, default_coord = "official", "norm1000"
    for prefix, pair in MODEL_PRESETS.items():
        if prefix in low:
            default_style, default_coord = pair
            break
    style = default_style if prompt_style == "auto" else prompt_style
    cmode = default_coord if coord_mode == "auto" else coord_mode
    if style not in PROMPT_TEMPLATES:
        raise ValueError(f"Unknown MedSG prompt style {style!r}; valid: {sorted(PROMPT_TEMPLATES)}")
    if cmode not in {"norm1000", "pixel"}:
        raise ValueError(f"Unknown MedSG coord mode {cmode!r}; valid: norm1000, pixel")
    return style, cmode


BARE_BRACKET_RE = re.compile(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]")
PAREN_PAIR_RE = re.compile(
    r"\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*,\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)"
)
PAREN_QUAD_RE = re.compile(r"\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)")


def _valid_any_box(box: list[float] | None, *, max_coord: float = 10000.0) -> bool:
    if not isinstance(box, list) or len(box) != 4:
        return False
    if any(type(value) not in (int, float) for value in box):
        return False
    x1, y1, x2, y2 = box
    return 0 <= x1 < x2 <= max_coord and 0 <= y1 < y2 <= max_coord


def _extract_single_box(text: str) -> list[float] | None:
    """Extract the first valid prediction using the MedSG model-native formats."""
    cleaned = strip_thinking(text or "")
    if not cleaned:
        return None
    doc = parse_json_document(cleaned, list)
    if _valid_any_box(doc):
        return list(map(float, doc))
    for item in doc or []:
        if isinstance(item, dict):
            item = item.get("bbox_2d") or item.get("box_2d") or item.get("bbox")
        if _valid_any_box(item):
            return list(map(float, item))
    fences = CODE_FENCE.findall(cleaned)
    candidate = fences[-1] if fences else cleaned
    for pattern in (PAREN_PAIR_RE, BARE_BRACKET_RE, PAREN_QUAD_RE):
        for match in pattern.finditer(candidate):
            box = list(map(float, match.groups()))
            if _valid_any_box(box):
                return box
    return None


def _compute_box_iou(box: list[float] | None, ref: dict, coord_mode: str = "norm1000") -> float:
    if not box:
        return 0.0
    golden_1000 = ref["golden"]
    golden_px = ref.get("golden_px")
    if coord_mode == "pixel":
        if not golden_px:
            raise ValueError("Missing pixel reference for pixel evaluation")
        return iou(box, list(map(float, golden_px)))
    return iou(box, list(map(float, golden_1000))) if valid_box(box) else 0.0


def score_item(ref: dict, answer: dict | None, *, coord_mode: str = "norm1000") -> dict[str, Any]:
    if coord_mode not in {"norm1000", "pixel"}:
        raise ValueError(f"Unsupported coordinate system: {coord_mode}")
    text = (answer.get("output") or "") if answer and not answer.get("error") else ""
    box = _extract_single_box(text)
    score = _compute_box_iou(box, ref, coord_mode=coord_mode)

    if answer is None:
        status = "missing"
    elif answer.get("error"):
        status = "run_error"
    elif not strip_thinking(text):
        status = "empty"
    elif box is None:
        status = "parse_failure"
    else:
        status = "answered"

    return {
        "id": ref["id"],
        "group": ref.get("group"),
        "status": status,
        "format_ok": box is not None,
        "truncated": bool(answer and answer.get("finish_reason") == "length"),
        "pred_box": box,
        "iou": round(score, 6),
    }


def _pct(val: float) -> float:
    return round(100.0 * val, 2)


def _agg(rows: list[dict]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {"n": 0}
    return {
        "n": n,
        "mean_iou": _pct(sum(r["iou"] for r in rows) / n),
        "acc_at_0_30": _pct(sum(r["iou"] >= 0.30 for r in rows) / n),
        "acc_at_0_50": _pct(sum(r["iou"] >= 0.50 for r in rows) / n),
        "acc_at_0_70": _pct(sum(r["iou"] >= 0.70 for r in rows) / n),
        "format_rate": _pct(sum(r["format_ok"] for r in rows) / n),
        "status": dict(Counter(r["status"] for r in rows)),
    }


def score_task(task: LoadedTask, answers: dict[str, dict], *, coord_mode: str = "norm1000") -> dict[str, Any]:
    rows = [score_item(ref, answers.get(ref["id"]), coord_mode=coord_mode) for ref in task.references.values()]
    overall = _agg(rows)
    by_task = {
        grp: _agg([r for r in rows if r["group"] == grp])
        for grp in sorted({r["group"] for r in rows if r["group"]})
    }
    report = {
        "benchmark": "medsg",
        "task": task.config.name,
        "questions": len(rows),
        "coord_mode": coord_mode,
        "primary_scores": {
            "mean_iou": overall["mean_iou"],
            "acc_at_0_30": overall["acc_at_0_30"],
            "acc_at_0_50": overall["acc_at_0_50"],
            "acc_at_0_70": overall["acc_at_0_70"],
        },
        "reference_scores": {
            "format_rate": overall["format_rate"],
        },
        "status": overall["status"],
        "by_task": {
            k: {
                "mean_iou": v["mean_iou"],
                "acc_at_0_50": v["acc_at_0_50"],
            }
            for k, v in by_task.items()
        },
    }
    return {"rows": rows, "report": report}
