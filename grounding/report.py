"""Offline HTML audit report generator reusing shared parsing utilities."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

from .config import select_tasks
from .io import LoadedTask, read_jsonl_dict
from .media import MIME_BY_SUFFIX, resolve_image_path
from .parsing import valid_box
from .benchmarks.medsg import _extract_single_box
from .benchmarks.external_ood import _extract_gt_boxes as _extract_ood_gt_boxes, extract_pred_boxes as _extract_ood_pred_boxes
from .benchmarks.mentx_grounding import FOLLOWUP_BOX_KEYS, parse_followup, parse_localization


def _extract_boxes_for_display(task_name: str, ref: dict | None, text: str) -> tuple[dict[int, list], dict[int, list]]:
    """Return ({frame_idx: [gt_boxes]}, {frame_idx: [pred_boxes]})."""
    gt: dict[int, list] = {}
    pred: dict[int, list] = {}
    golden = ref.get("golden") if ref else None

    if task_name == "medsg":
        target = (ref or {}).get("target_image_index", 0)
        if valid_box(golden):
            gt[target] = [golden]
        box = _extract_single_box(text)
        if box:
            pred[target] = [box]
    elif task_name == "t1_localization":
        if isinstance(golden, dict):
            gt[0] = [x["bbox"] for x in golden.get("lesions", []) if valid_box(x.get("bbox"))]
        pred[0] = parse_localization(text) or []
    elif task_name == "t2_followup":
        if isinstance(golden, dict):
            for idx, key in enumerate(("bbox_1", "bbox_2")):
                if valid_box(golden.get(key)):
                    gt[idx] = [golden[key]]
        norm = parse_followup(text)
        if norm:
            for idx, key in enumerate(FOLLOWUP_BOX_KEYS):
                if valid_box(norm.get(key)):
                    pred[idx] = [norm[key]]
    elif task_name == "external_ood":
        ood_gt = _extract_ood_gt_boxes(golden)
        if ood_gt:
            gt[0] = ood_gt
        ood_pred = _extract_ood_pred_boxes(text)
        if ood_pred:
            pred[0] = ood_pred
    return gt, pred


def _img_data_uri(path: Path) -> str | None:
    if not path.is_file():
        return None
    mime = MIME_BY_SUFFIX.get(path.suffix.lower(), "image/png")
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _svg_overlay(uri: str, gt_boxes: list, pred_boxes: list) -> str:
    rects = []
    for b in gt_boxes:
        rects.append(
            f'<rect x="{b[0]}" y="{b[1]}" width="{b[2]-b[0]}" height="{b[3]-b[1]}" '
            f'fill="none" stroke="#16a34a" stroke-width="6"/>'
        )
    for b in pred_boxes:
        rects.append(
            f'<rect x="{b[0]}" y="{b[1]}" width="{b[2]-b[0]}" height="{b[3]-b[1]}" '
            f'fill="none" stroke="#f97316" stroke-width="6" stroke-dasharray="14,8"/>'
        )
    return (
        '<div style="position:relative;display:inline-block;max-width:360px;margin:4px;">'
        f'<img src="{uri}" style="display:block;width:100%;height:auto;border:1px solid #ddd;"/>'
        f'<svg viewBox="0 0 1000 1000" preserveAspectRatio="none" '
        f'style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;">{"".join(rects)}</svg>'
        "</div>"
    )


def generate_html_report(
    answers_dir: Path,
    results_dir: Path,
    data_dir: Path,
    out_html: Path,
    *,
    benchmark: str = "all",
    limit_per_task: int = 0,
    media_override: Path | None = None,
    mentx_data_dir: Path | None = None,
) -> Path:
    summary_path = results_dir / "summary.json"
    summary_text = summary_path.read_text(encoding="utf-8") if summary_path.is_file() else "{}"

    sections = []
    for task_cfg in select_tasks(benchmark=benchmark):
        ans_path = answers_dir / f"{task_cfg.name}.jsonl"
        if not ans_path.is_file():
            continue
        root = mentx_data_dir if task_cfg.benchmark == "mentx_grounding" and mentx_data_dir else data_dir
        task = LoadedTask.load(task_cfg, root, media_override=media_override)
        answers = task.read_answers(ans_path)
        per_item_path = results_dir / task_cfg.name / "per_item.jsonl"
        scores = read_jsonl_dict(per_item_path) if per_item_path.is_file() else {}

        items = list(task.samples.values())
        if limit_per_task > 0:
            items = items[:limit_per_task]

        cards = []
        for s in items:
            sid = s["id"]
            ref = task.references.get(sid)
            ans = answers.get(sid, {"output": ""})
            sc = scores.get(sid, {})
            gt_map, pred_map = _extract_boxes_for_display(task_cfg.name, ref, "" if ans.get("error") else ans.get("output", ""))
            img_blocks = []
            for idx, im in enumerate(s["images"]):
                p = resolve_image_path(im["path"], task.media_dir)
                uri = _img_data_uri(p)
                if uri:
                    img_blocks.append(_svg_overlay(uri, gt_map.get(idx, []), pred_map.get(idx, [])))
                else:
                    img_blocks.append(f'<div style="color:#888;">[Missing image: {html.escape(im["path"])}]</div>')

            cards.append(
                f'<div style="border:1px solid #e5e7eb;border-radius:8px;padding:12px;margin:12px 0;">'
                f'<div><b>{html.escape(sid)}</b> &nbsp; '
                f'<code style="font-size:12px;">{html.escape(json.dumps(sc, ensure_ascii=False))}</code></div>'
                f'<div style="margin:8px 0;">{"".join(img_blocks)}</div>'
                f'<details><summary>Prompt</summary><pre style="white-space:pre-wrap;">{html.escape(s["question"])}</pre></details>'
                f'<div><b>Output:</b><pre style="white-space:pre-wrap;background:#f8fafc;padding:8px;">{html.escape(ans.get("output", ""))}</pre></div>'
                f"</div>"
            )
        sections.append(f"<h2>{html.escape(task_cfg.benchmark)} / {html.escape(task_cfg.name)} ({len(cards)} items)</h2>" + "".join(cards))

    doc = (
        "<!doctype html><html lang='zh'><head><meta charset='utf-8'>"
        "<title>MentX-MedEval Audit Report</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;}"
        "pre{overflow:auto;}</style></head><body>"
        "<h1>MentX-MedEval Visual Audit Report</h1>"
        "<p>Green solid = Ground Truth; Orange dashed = Predicted Box.</p>"
        f"<h2>Summary</h2><pre style='background:#f1f5f9;padding:12px;'>{html.escape(summary_text)}</pre>"
        f"{''.join(sections)}</body></html>"
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    return out_html
