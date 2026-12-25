"""Prepare external benchmarks (MedSG-Bench full 9,630q official loader and local image linker)."""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from PIL import Image

from .io import file_sha256, write_jsonl

ORDINAL_MAP = {
    "first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2,
    "fourth": 3, "4th": 3, "fifth": 4, "5th": 4, "sixth": 5, "6th": 5,
}
TASK8_IMG_RE = re.compile(r"in the (\d+)(?:st|nd|rd|th) image", re.I)
ORDINAL_IMG_RE = re.compile(r"in the (first|second|third|fourth|fifth|sixth|\d+(?:st|nd|rd|th)) image", re.I)


def _infer_target_image_idx(task_num: int, item: dict) -> int:
    n_imgs = len(item["images"])
    if task_num in (1, 2, 5):
        return min(1, n_imgs - 1)
    if task_num == 6:
        return 0
    if task_num == 8:
        m = TASK8_IMG_RE.search(item.get("additional_info") or "")
        if m:
            return max(0, min(int(m.group(1)) - 1, n_imgs - 1))
        return 0
    # Tasks 3, 4, 7: question mentions source image first ("in the first image") and target image last
    # ("in the third/fourth image"), so take the LAST ordinal match.
    matches = ORDINAL_IMG_RE.findall(item.get("question") or "")
    if matches:
        tok = matches[-1].lower()
        if tok in ORDINAL_MAP:
            return max(0, min(ORDINAL_MAP[tok], n_imgs - 1))
    return n_imgs - 1


def prepare_medsg_official(
    source_dir: Path,
    data_dir: Path,
    *,
    copy_files: bool = False,
    prompt_style: str = "official",
) -> tuple[int, int]:
    """Build full 9,630-question MedSG-Bench manifest directly from official Task1.json..Task8.json.

    `source_dir` should contain `Task1.json`..`Task8.json` and `Task1/`..`Task8/` image folders
    (after extracting the task archives from Hugging Face MedSG-Bench/MedSG-Bench).
    Returns (num_questions, num_missing_images).
    """
    if (source_dir / "MedSG-Bench" / "Task1.json").is_file():
        source_dir = source_dir / "MedSG-Bench"
    bench_dir = data_dir / "medsg"
    bench_dir.mkdir(parents=True, exist_ok=True)

    samples: list[dict] = []
    refs: list[dict] = []
    missing = 0
    linked_cache: set[str] = set()

    for task_num in range(1, 9):
        json_path = source_dir / f"Task{task_num}.json"
        if not json_path.is_file():
            raise FileNotFoundError(f"Official MedSG-Bench file not found: {json_path}")
        items = json.loads(json_path.read_text(encoding="utf-8"))
        for idx, item in enumerate(items):
            item_id = f"T{task_num}_{idx}"
            img_entries = []
            target_idx = _infer_target_image_idx(task_num, item)
            target_size = None

            ok = True
            for i_pos, raw_p in enumerate(item["images"]):
                fname = Path(raw_p).name
                src_img = source_dir / f"Task{task_num}" / fname
                if not src_img.is_file():
                    missing += 1
                    ok = False
                    break
                rel_p = f"images/Task{task_num}/{fname}"
                dst_img = bench_dir / rel_p
                if rel_p not in linked_cache:
                    dst_img.parent.mkdir(parents=True, exist_ok=True)
                    if dst_img.exists() or dst_img.is_symlink():
                        dst_img.unlink()
                    if copy_files:
                        shutil.copy2(src_img, dst_img)
                    else:
                        os.symlink(src_img.resolve(), dst_img)
                    linked_cache.add(rel_p)
                if i_pos == target_idx:
                    with Image.open(src_img) as im:
                        target_size = list(im.size)
                img_entries.append({"path": rel_p})

            if not ok or target_size is None:
                continue

            w, h = target_size
            ans_px = item["answer"]
            golden_1000 = [
                max(0, min(1000, int(round(ans_px[0] * 1000.0 / w)))),
                max(0, min(1000, int(round(ans_px[1] * 1000.0 / h)))),
                max(0, min(1000, int(round(ans_px[2] * 1000.0 / w)))),
                max(0, min(1000, int(round(ans_px[3] * 1000.0 / h)))),
            ]
            # Keep all 9,630 official rows (including 7 zero-width/height official boxes in Task3/Task4)

            from .benchmarks.medsg import PROMPT_TEMPLATES
            suffix = PROMPT_TEMPLATES[prompt_style]
            q_raw = item["question"]
            if prompt_style not in {"official", "qwen_vl"}:
                q_raw = q_raw.replace("<|object_ref_start|>", '"').replace("<|object_ref_end|>", '"')
            extra_target = f" Target image: image {target_idx + 1}." if task_num == 8 else ""
            question = f"{q_raw}{extra_target}\n{suffix}"
            samples.append({"id": item_id, "images": img_entries, "question": question})
            refs.append({
                "id": item_id,
                "group": f"T{task_num}",
                "target_image_index": target_idx,
                "target_size": target_size,
                "scoring_rule": "single_box",
                "golden": golden_1000,
                "golden_px": ans_px,
                "scoring_options": {"deduplicate_identical_boxes": task_num == 1},
            })

    write_jsonl(bench_dir / "samples.jsonl", samples)
    write_jsonl(bench_dir / "references.jsonl", refs)
    return len(samples), missing


def prepare_external_images(
    benchmark: str,
    source_dir: Path,
    data_dir: Path,
    *,
    copy_files: bool = False,
) -> tuple[int, int, int]:
    """Link/copy official images for existing samples.jsonl and verify SHA-256."""
    bench_dir = data_dir / benchmark
    samples_path = bench_dir / "samples.jsonl"
    if not samples_path.is_file():
        raise FileNotFoundError(f"Samples file not found: {samples_path}")

    by_rel: dict[str, Path] = {}
    by_name: dict[str, Path] = {}
    for p in source_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            by_rel[p.relative_to(source_dir).as_posix()] = p
            by_name[p.name] = p

    prepared = missing = bad_hash = 0
    seen: set[str] = set()
    for line in samples_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for im in row["images"]:
            rel = im["path"]
            if rel in seen:
                continue
            seen.add(rel)
            dst = bench_dir / rel
            src = by_rel.get(rel) or by_rel.get(rel.removeprefix("images/")) or by_name.get(Path(rel).name)
            if src is None:
                missing += 1
                continue
            if im.get("sha256") and file_sha256(src) != im["sha256"]:
                bad_hash += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if copy_files:
                shutil.copy2(src, dst)
            else:
                os.symlink(src.resolve(), dst)
            prepared += 1
    return prepared, missing, bad_hash

