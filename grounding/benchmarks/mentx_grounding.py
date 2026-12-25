"""Benchmark 1: MentX-Grounding-Bench (T1 unified single-image localization & specificity + T2 longitudinal follow-up)."""
from __future__ import annotations

import json
import re
from collections import Counter
from statistics import mean
from typing import Any

from ..io import LoadedTask
from ..parsing import (
    JSON_DECODER,
    iou,
    strip_thinking,
    valid_box,
)

MATCH_IOU = 0.30
FULL_CREDIT_IOU = 0.75
FOLLOWUP_KEYS = ("方向", "理由", "图1病灶框", "图2病灶框")
FOLLOWUP_BOX_KEYS = ("图1病灶框", "图2病灶框")
DIRECTION_MAP = {"增大": "enlarge", "缩小": "shrink", "稳定": "stable", "无法判断": "uncertain"}
FOLLOWUP_WEIGHTS = {"direction": 60.0, "localization": 40.0}


def _pct(rate: float | None) -> float | None:
    return round(100.0 * rate, 2) if rate is not None else None


def iou_credit(value: float) -> float:
    if value < MATCH_IOU:
        return 0.0
    return min(value, FULL_CREDIT_IOU) / FULL_CREDIT_IOU


def hungarian_match(pred_boxes: list[list[float]], gt_boxes: list[list[float]]) -> list[tuple[int, int, float]]:
    """Optimal 1-to-1 bipartite matching maximizing total IoU (Hungarian algorithm)."""
    if not pred_boxes or not gt_boxes:
        return []
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    iou_mat = np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float64)
    for i, p in enumerate(pred_boxes):
        for j, g in enumerate(gt_boxes):
            iou_mat[i, j] = iou(p, g)
    row_ind, col_ind = linear_sum_assignment(-iou_mat)
    return [(int(i), int(j), float(iou_mat[i, j])) for i, j in zip(row_ind, col_ind) if iou_mat[i, j] > 0.0]


def _final_object(text: str) -> dict | None:
    """Decode one complete answer. Never search prose or repair truncated JSON."""
    text = strip_thinking(text)
    fence = re.fullmatch(r"`{3}(?:json)?\s*(.*?)\s*`{3}", text, re.I | re.S)
    if fence:
        text = fence[1].strip()
    try:
        doc = JSON_DECODER.decode(text)
    except (ValueError, RecursionError):
        return None
    return doc if isinstance(doc, dict) else None


def parse_localization(text: str) -> list | None:
    """None is invalid. An empty list is an explicit negative."""
    doc = _final_object(text)
    if doc is None or set(doc) != {"lesions"} or not isinstance(doc["lesions"], list):
        return None
    boxes = []
    for item in doc["lesions"]:
        if not isinstance(item, dict) or set(item) != {"bbox"} or not valid_box(item["bbox"], require_int=True):
            return None
        boxes.append(item["bbox"])
    return boxes


def parse_followup(text: str) -> dict | None:
    doc = _final_object(text)
    if doc is None or set(doc) != set(FOLLOWUP_KEYS):
        return None
    if not isinstance(doc["方向"], str) or doc["方向"] not in DIRECTION_MAP:
        return None
    if not isinstance(doc["理由"], str) or not doc["理由"].strip():
        return None
    if any(doc[k] is not None and not valid_box(doc[k], require_int=True) for k in FOLLOWUP_BOX_KEYS):
        return None
    return doc


def _status(answer: dict | None, valid: bool) -> str:
    if answer is None:
        return "missing"
    if answer.get("error"):
        return "run_error"
    if valid:
        return "answered"
    return "parse_failure" if strip_thinking(answer.get("output") or "") else "empty"


def _score_t1_item(ref: dict, answer: dict | None) -> dict[str, Any]:
    boxes = parse_localization(answer.get("output") or "") if answer and not answer.get("error") else None
    valid = boxes is not None
    status = _status(answer, valid)
    pred_boxes = boxes or []
    # One unmatched prediction per invalid answer, even on a negative image.
    predicted = len(pred_boxes) if valid else 1
    gt_boxes = [it["bbox"] for it in ref["golden"].get("lesions", []) if valid_box(it.get("bbox"))]
    is_positive = bool(ref.get("is_positive", len(gt_boxes) > 0))
    if valid:
        decision = "positive_with_box" if pred_boxes else "explicit_negative"
    else:
        decision = "parse_failure" if status == "parse_failure" else "empty_or_error"

    if is_positive:
        matched = hungarian_match(pred_boxes, gt_boxes)
        matched_iou_sum = sum(s for _, _, s in matched)
        credit = sum(iou_credit(s) for _, _, s in matched)
        hits_030 = sum(s >= 0.30 for _, _, s in matched)
        hits_050 = sum(s >= 0.50 for _, _, s in matched)
        return {
            "id": ref["id"],
            "region": ref["region"],
            "modality": ref.get("modality"),
            "is_positive": True,
            "status": status,
            "format_ok": valid,
            "truncated": bool(answer and answer.get("finish_reason") == "length"),
            "decision": decision,
            "reference_boxes": len(gt_boxes),
            "predicted_boxes": predicted,
            "matched_iou_sum": round(matched_iou_sum, 6),
            "hits_030": hits_030,
            "hits_050": hits_050,
            "iou_credit": round(credit, 6),
        }

    # Negative sample: ONLY explicit_negative earns specificity credit
    explicit_neg = status == "answered" and decision == "explicit_negative"
    return {
        "id": ref["id"],
        "region": ref["region"],
        "modality": ref.get("modality"),
        "is_positive": False,
        "status": status,
        "format_ok": valid,
        "truncated": bool(answer and answer.get("finish_reason") == "length"),
        "decision": decision,
        "reference_boxes": 0,
        "predicted_boxes": predicted,
        "false_positive_boxes": predicted,
        "explicit_negative": explicit_neg,
    }


def _t1_region_summary(rows: list[dict]) -> dict[str, Any]:
    pos = [r for r in rows if r["is_positive"]]
    neg = [r for r in rows if not r["is_positive"]]
    out: dict[str, Any] = {
        "questions": len(rows),
        "positive_questions": len(pos),
        "negative_questions": len(neg),
        "format_rate": _pct(sum(r["format_ok"] for r in rows) / len(rows)) if rows else None,
    }
    if pos:
        gt_total = sum(r["reference_boxes"] for r in pos)
        pred_total = sum(r["predicted_boxes"] for r in pos)
        denom = gt_total + pred_total
        hits_030 = sum(r["hits_030"] for r in pos)
        hits_050 = sum(r["hits_050"] for r in pos)
        out["gt_boxes"] = gt_total
        out["pred_boxes"] = pred_total
        out["mean_iou"] = _pct(sum(r["matched_iou_sum"] for r in pos) / gt_total) if gt_total else 0.0
        out["precision_at_0_50"] = _pct(hits_050 / pred_total) if pred_total else 0.0
        out["recall_at_0_50"] = _pct(hits_050 / gt_total) if gt_total else 0.0
        out["f1_at_0_50"] = _pct(2 * hits_050 / denom) if denom else 0.0
        out["precision_at_0_30"] = _pct(hits_030 / pred_total) if pred_total else 0.0
        out["recall_at_0_30"] = _pct(hits_030 / gt_total) if gt_total else 0.0
        out["f1_at_0_30"] = _pct(2 * hits_030 / denom) if denom else 0.0
        out["all_boxes_hit_at_0_30"] = _pct(sum(r["hits_030"] == r["reference_boxes"] for r in pos) / len(pos))
    fp_neg = sum(r["false_positive_boxes"] for r in neg) if neg else 0
    if pos:
        pred_with_neg = pred_total + fp_neg
        denom_ov = gt_total + pred_with_neg
        out["overall_precision_at_0_50"] = _pct(hits_050 / pred_with_neg) if pred_with_neg else 0.0
        out["overall_f1_at_0_50"] = _pct(2 * hits_050 / denom_ov) if denom_ov else 0.0
        out["overall_f1_at_0_30"] = _pct(2 * hits_030 / denom_ov) if denom_ov else 0.0
    if neg:
        out["specificity"] = _pct(sum(r["explicit_negative"] for r in neg) / len(neg))
        out["false_positive_boxes"] = fp_neg
        out["fp_per_negative_image"] = round(fp_neg / len(neg), 3)
    return out


def score_t1(task: LoadedTask, answers: dict[str, dict]) -> dict[str, Any]:
    rows = [_score_t1_item(ref, answers.get(ref["id"])) for ref in task.references.values()]
    regions = sorted({r["region"] for r in rows})
    by_region = {reg: _t1_region_summary([r for r in rows if r["region"] == reg]) for reg in regions}

    pos_all = [r for r in rows if r["is_positive"]]
    neg_all = [r for r in rows if not r["is_positive"]]
    n_total = len(rows)

    gt_all = sum(r["reference_boxes"] for r in pos_all)
    pred_all = sum(r["predicted_boxes"] for r in pos_all)
    denom_all = gt_all + pred_all
    hits_050 = sum(r["hits_050"] for r in pos_all)
    hits_030 = sum(r["hits_030"] for r in pos_all)

    pos_regions = [v for v in by_region.values() if v["positive_questions"] > 0]
    macro_f1_050 = round(mean(v["f1_at_0_50"] for v in pos_regions), 2) if pos_regions else 0.0
    macro_f1_030 = round(mean(v["f1_at_0_30"] for v in pos_regions), 2) if pos_regions else 0.0
    overall_macro_f1_050 = round(mean(v["overall_f1_at_0_50"] for v in pos_regions), 2) if pos_regions else 0.0
    overall_macro_f1_030 = round(mean(v["overall_f1_at_0_30"] for v in pos_regions), 2) if pos_regions else 0.0

    # Optional per-source breakdown using provenance.jsonl
    by_source: dict[str, Any] = {}
    prov_path = task.data_dir / "mentx_grounding" / "provenance.jsonl"
    if prov_path.exists():
        src_map = {}
        for ln in prov_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                src_map[obj["id"]] = obj.get("source_dataset", "unknown")
        sources = sorted({src_map.get(r["id"], "unknown") for r in rows})
        by_source = {src: _t1_region_summary([r for r in rows if src_map.get(r["id"], "unknown") == src]) for src in sources}

    neg_ok = sum(r["explicit_negative"] for r in neg_all)
    fp_neg_boxes = sum(r["false_positive_boxes"] for r in neg_all)
    pred_with_neg = pred_all + fp_neg_boxes
    denom_overall = gt_all + pred_with_neg

    report = {
        "benchmark": "mentx_grounding",
        "task": task.config.name,
        "questions": n_total,
        "positive_questions": len(pos_all),
        "negative_questions": len(neg_all),
        "primary_scores": {
            "f1_at_0_50": _pct(2 * hits_050 / denom_all) if denom_all else 0.0,
            "overall_f1_at_0_50": _pct(2 * hits_050 / denom_overall) if denom_overall else 0.0,
            "precision_at_0_50": _pct(hits_050 / pred_all) if pred_all else 0.0,
            "overall_precision_at_0_50": _pct(hits_050 / pred_with_neg) if pred_with_neg else 0.0,
            "recall_at_0_50": _pct(hits_050 / gt_all) if gt_all else 0.0,
            "f1_at_0_30": _pct(2 * hits_030 / denom_all) if denom_all else 0.0,
            "overall_f1_at_0_30": _pct(2 * hits_030 / denom_overall) if denom_overall else 0.0,
            "precision_at_0_30": _pct(hits_030 / pred_all) if pred_all else 0.0,
            "recall_at_0_30": _pct(hits_030 / gt_all) if gt_all else 0.0,
            "macro_f1_at_0_50": macro_f1_050,
            "overall_macro_f1_at_0_50": overall_macro_f1_050,
            "macro_f1_at_0_30": macro_f1_030,
            "overall_macro_f1_at_0_30": overall_macro_f1_030,
            "mean_iou": _pct(sum(r["matched_iou_sum"] for r in pos_all) / gt_all) if gt_all else 0.0,
            "specificity": _pct(neg_ok / len(neg_all)) if neg_all else None,
            "fp_per_negative_image": round(fp_neg_boxes / len(neg_all), 3) if neg_all else 0.0,
        },
        "reference_scores": {
            "format_rate": _pct(sum(r["format_ok"] for r in rows) / n_total) if n_total else 0.0,
            "all_boxes_hit_at_0_30": _pct(sum(r["hits_030"] == r["reference_boxes"] for r in pos_all) / len(pos_all)) if pos_all else 0.0,
            "false_positive_boxes_on_negatives": fp_neg_boxes,
            "iou_weighted_f1": _pct(2 * sum(r["iou_credit"] for r in pos_all) / denom_all) if denom_all else 0.0,
        },
        "status": dict(Counter(r["status"] for r in rows)),
        "by_region": by_region,
        **({"by_source": by_source} if by_source else {}),
    }
    return {"rows": rows, "report": report}


def derive_followup_direction(golden: dict, options: dict | None = None) -> str:
    """Derive 3-class direction using benchmark-defined progression criteria (|Δmm| >= 2.0 and |Δ%| > 10.0)."""
    opts = options or {}
    min_mm = float(opts.get("min_delta_mm", 2.0))
    min_pct = float(opts.get("min_delta_percent", 10.0))
    dmm = float(golden["delta_mm"])
    dpct = float(golden["delta_percent"])
    if abs(dmm) >= min_mm and abs(dpct) > min_pct:
        return "enlarge" if dmm > 0 else "shrink"
    return "stable"


def _score_t2_item(ref: dict, answer: dict | None) -> dict[str, Any]:
    golden = ref["golden"]
    gt_dir = derive_followup_direction(golden, ref.get("scoring_options"))
    doc = parse_followup(answer.get("output") or "") if answer and not answer.get("error") else None
    form_ok = doc is not None
    status = _status(answer, form_ok)
    pred_dir = DIRECTION_MAP[doc["方向"]] if doc else None
    direction_ok = pred_dir == gt_dir
    frames = [
        iou(doc[k], golden[f"bbox_{i}"]) if doc and doc[k] is not None else 0.0
        for i, k in enumerate(FOLLOWUP_BOX_KEYS, 1)
    ]

    return {
        "id": ref["id"],
        "gt_direction": gt_dir,
        "pred_direction": pred_dir,
        "status": status,
        "format_ok": form_ok,
        "truncated": bool(answer and answer.get("finish_reason") == "length"),
        "direction_ok": direction_ok,
        "frame_iou": [round(v, 6) for v in frames],
        "frame_credit": [round(iou_credit(v), 6) for v in frames],
    }


def _followup_weighted(rows: list[dict]) -> float:
    n = len(rows)
    if not n:
        return 0.0
    valid = [r for r in rows if r["format_ok"]]
    dir_score = sum(r["direction_ok"] for r in valid) / n * FOLLOWUP_WEIGHTS["direction"]
    loc_credit = sum(sum(r["frame_credit"]) for r in valid)
    loc_score = loc_credit / (2 * n) * FOLLOWUP_WEIGHTS["localization"]
    return round(dir_score + loc_score, 2)


def score_t2(task: LoadedTask, answers: dict[str, dict]) -> dict[str, Any]:
    rows = [_score_t2_item(ref, answers.get(ref["id"])) for ref in task.references.values()]
    n = len(rows)
    ws = _followup_weighted(rows)
    dir_acc = _pct(sum(r["direction_ok"] for r in rows) / n) if n else 0.0
    mean_frame_iou = _pct(sum(sum(r["frame_iou"]) for r in rows) / (2 * n)) if n else 0.0
    both_hit_050 = _pct(sum(min(r["frame_iou"]) >= 0.50 for r in rows) / n) if n else 0.0
    both_hit_030 = _pct(sum(min(r["frame_iou"]) >= 0.30 for r in rows) / n) if n else 0.0
    joint_030 = _pct(sum(r["direction_ok"] and min(r["frame_iou"]) >= 0.30 for r in rows) / n) if n else 0.0
    joint_050 = _pct(sum(r["direction_ok"] and min(r["frame_iou"]) >= 0.50 for r in rows) / n) if n else 0.0

    report = {
        "benchmark": "mentx_grounding",
        "task": task.config.name,
        "questions": n,
        "primary_scores": {
            "direction_acc": dir_acc,
            "mean_frame_iou": mean_frame_iou,
            "both_frames_hit_at_0_50": both_hit_050,
            "both_frames_hit_at_0_30": both_hit_030,
            "joint_acc_at_0_50": joint_050,
            "joint_acc_at_0_30": joint_030,
        },
        "reference_scores": {
            "format_rate": _pct(sum(r["format_ok"] for r in rows) / n) if n else 0.0,
            "weighted_score": ws,
        },
        "status": dict(Counter(r["status"] for r in rows)),
    }
    return {"rows": rows, "report": report}


def score_task(task: LoadedTask, answers: dict[str, dict]) -> dict[str, Any]:
    if task.config.name == "t1_localization":
        return score_t1(task, answers)
    if task.config.name == "t2_followup":
        return score_t2(task, answers)
    raise ValueError(f"Unsupported mentx_grounding task: {task.config.name!r}")
