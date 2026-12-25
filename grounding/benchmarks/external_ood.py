"""Benchmark 3: Out-of-Domain External Clinical Grounding (Hungarian mIoU & F1@0.50)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
from statistics import mean
from typing import Any

from ..io import LoadedTask
from ..parsing import strip_thinking, valid_box
from .mentx_grounding import hungarian_match

_BARE_BOX_RE = re.compile(r"[0-9]{1,4}(?:[ \t]*,[ \t]*[0-9]{1,4}){3}")
_BRACKET_BOX_RE = re.compile(
    r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
)


def _pct(rate: float | None) -> float | None:
    return round(100.0 * rate, 2) if rate is not None else None


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 1.0


def extract_pred_boxes(raw_text: str) -> list[list[float]]:
    """Extract [x1, y1, x2, y2] boxes from either structured JSON or bracketed or bare box lines."""
    clean = strip_thinking(raw_text or "")
    if not clean:
        return []
    # A bare answer must consist entirely of one integer quadruple per line.
    # Never harvest numbers from explanatory text or repair partial boxes.
    lines = [line.strip() for line in clean.splitlines() if line.strip()]
    if lines and all(_BARE_BOX_RE.fullmatch(line) for line in lines):
        bare = [[int(v) for v in line.split(",")] for line in lines]
        return bare if all(valid_box(b, require_int=True) for b in bare) else []
    boxes: list[list[float]] = []
    for m in _BRACKET_BOX_RE.finditer(clean):
        box = [float(m.group(i)) for i in range(1, 5)]
        if valid_box(box):
            boxes.append(box)
    return boxes


def mask_to_bboxes(mask_path: str | Path, *, min_area_px: int = 1) -> list[list[int]]:
    """Convert a binary/grayscale segmentation mask into normalized [0, 1000] bounding boxes."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import label as cc_label

    arr = np.asarray(Image.open(mask_path).convert("L"))
    h, w = arr.shape[:2]
    if h == 0 or w == 0:
        return []
    binary = arr > 0
    labeled, n_comp = cc_label(binary)
    boxes: list[list[int]] = []
    for cid in range(1, n_comp + 1):
        ys, xs = np.where(labeled == cid)
        if ys.size < min_area_px:
            continue
        x1 = int(round(1000.0 * float(xs.min()) / w))
        y1 = int(round(1000.0 * float(ys.min()) / h))
        x2 = int(round(1000.0 * float(xs.max() + 1) / w))
        y2 = int(round(1000.0 * float(ys.max() + 1) / h))
        x1, y1 = max(0, min(999, x1)), max(0, min(999, y1))
        x2, y2 = max(x1 + 1, min(1000, x2)), max(y1 + 1, min(1000, y2))
        boxes.append([x1, y1, x2, y2])
    return boxes


def _extract_gt_boxes(golden: Any) -> list[list[float]]:
    if isinstance(golden, dict):
        if "bboxes" in golden and isinstance(golden["bboxes"], list):
            return [b for b in golden["bboxes"] if valid_box(b)]
        if "lesions" in golden and isinstance(golden["lesions"], list):
            return [x["bbox"] for x in golden["lesions"] if isinstance(x, dict) and valid_box(x.get("bbox"))]
        if "bbox" in golden and valid_box(golden["bbox"]):
            return [golden["bbox"]]
    elif isinstance(golden, list):
        if len(golden) == 4 and all(isinstance(v, (int, float)) for v in golden) and valid_box(golden):
            return [golden]
        return [b for b in golden if valid_box(b)]
    return []


def score_task(task: LoadedTask, answers: dict[str, dict]) -> dict[str, Any]:
    """Score external OOD clinical grounding cohorts via Hungarian 1-to-1 matched mIoU and F1@0.50."""
    per_item: list[dict[str, Any]] = []
    by_dataset_src_ious: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_dataset_hits50: dict[str, list[float]] = defaultdict(list)
    by_dataset_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # tp, fp, fn
    all_ious: list[float] = []
    all_hits50: list[float] = []
    tot_tp = tot_fp = tot_fn = 0
    answered = 0

    for qid, sample in task.samples.items():
        ref = task.references.get(qid, {})
        dataset_name = str(sample.get("dataset") or ref.get("dataset") or "external_ood")
        src_id = str(sample.get("source_sample_id") or ref.get("source_sample_id") or qid)
        gt_boxes = _extract_gt_boxes(ref.get("golden"))
        ans = answers.get(qid)
        raw = (ans or {}).get("output", "") if isinstance(ans, dict) and not ans.get("error") else ""
        if ans is not None and raw:
            answered += 1

        pred_boxes = extract_pred_boxes(raw)
        matches = hungarian_match(pred_boxes, gt_boxes)
        denom = max(len(gt_boxes), len(pred_boxes), 1)
        # Missing or malformed output must never get credit on a negative image.
        if gt_boxes:
            sample_miou = sum(m[2] for m in matches) / denom
            explicit_negative = False
        else:
            explicit_negative = bool(re.fullmatch(r"\[\s*\]", strip_thinking(raw or "")))
            sample_miou = float(explicit_negative)
        tp = sum(1 for m in matches if m[2] >= 0.50)
        fp = len(pred_boxes) - tp
        if not gt_boxes and not pred_boxes and not explicit_negative:
            fp = 1
        fn = len(gt_boxes) - tp
        hit50 = 1.0 if tp > 0 else 0.0

        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        c = by_dataset_counts[dataset_name]
        c[0] += tp
        c[1] += fp
        c[2] += fn

        all_ious.append(sample_miou)
        all_hits50.append(hit50)
        by_dataset_src_ious[dataset_name][src_id].append(sample_miou)
        by_dataset_hits50[dataset_name].append(hit50)
        per_item.append({
            "id": qid,
            "dataset": dataset_name,
            "source_sample_id": src_id,
            "gt_boxes": len(gt_boxes),
            "pred_boxes": len(pred_boxes),
            "hungarian_miou": round(sample_miou, 4),
            "hit_at_0_50": bool(hit50),
        })

    by_dataset = {}
    ds_mious = []
    for ds in sorted(by_dataset_src_ious):
        src_map = by_dataset_src_ious[ds]
        src_means = [mean(v) for v in src_map.values()]
        ds_miou = mean(src_means) if src_means else 0.0
        ds_mious.append(ds_miou)
        by_dataset[ds] = {
            "questions": sum(len(v) for v in src_map.values()),
            "source_samples": len(src_map),
            "miou": _pct(ds_miou),
            "f1_at_0_50": _pct(_f1(*by_dataset_counts[ds])),
            "acc_at_0_50": _pct(mean(by_dataset_hits50[ds])),
        }

    macro_miou = mean(ds_mious) if ds_mious else 0.0
    macro_f1 = mean([_f1(*by_dataset_counts[ds]) for ds in by_dataset_src_ious]) if by_dataset_src_ious else 0.0

    report = {
        "benchmark": "external_ood",
        "task": task.config.name,
        "questions": len(task.samples),
        "status": {"answered": answered, "missing": len(task.samples) - answered},
        "primary_scores": {
            "dataset_mean_miou": _pct(macro_miou),
            "dataset_mean_f1_at_0_50": _pct(macro_f1),
            "sample_mean_miou": _pct(mean(all_ious) if all_ious else 0.0),
            "f1_at_0_50": _pct(_f1(tot_tp, tot_fp, tot_fn)),
            "acc_at_0_50": _pct(mean(all_hits50) if all_hits50 else 0.0),
        },
        "by_dataset": by_dataset,
    }
    return {"report": report, "rows": per_item}
