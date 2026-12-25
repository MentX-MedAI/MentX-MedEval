import pytest
import json
from pathlib import Path
from PIL import Image

from grounding.config import DEFAULT_DATA_DIR, select_tasks
from grounding.io import LoadedTask, file_sha256
from grounding.media import resolve_image_path

pytestmark = pytest.mark.skipif(
    not (DEFAULT_DATA_DIR / "mentx_grounding" / "t1_localization" / "samples.jsonl").is_file(),
    reason="MentX-Grounding-Bench dataset is hosted separately on HuggingFace; pass --data-dir or download to run dataset integrity tests",
)


def test_mentx_grounding_images_8bit_and_sha256():
    if not (DEFAULT_DATA_DIR / "mentx_grounding" / "images").is_dir():
        pytest.skip("mentx_grounding images not present locally; download from HuggingFace dataset first")
    for task_cfg in select_tasks("mentx_grounding"):
        task = LoadedTask.load(task_cfg, DEFAULT_DATA_DIR)
        for sample in task.samples.values():
            for im in sample["images"]:
                p = resolve_image_path(im["path"], task.media_dir)
                assert p.is_file(), f"Missing image: {p}"
                assert file_sha256(p) == im["sha256"], f"SHA-256 mismatch: {p}"
                with Image.open(p) as img:
                    assert img.mode not in ("I;16", "I;16B", "I;16L", "I"), f"16-bit image not converted: {p}"


def test_t1_unified_prompt_and_chest_xray_consistency():
    task_cfg = select_tasks("mentx_grounding", ["t1_localization"])[0]
    task = LoadedTask.load(task_cfg, DEFAULT_DATA_DIR)
    assert len(task.samples) == 214
    for sid, sample in task.samples.items():
        assert '"lesions"' in sample["question"], f"Non-unified T1 prompt in {sid}"
        if sample["region"] == "chest_xray":
            first_line = sample["question"].splitlines()[0]
            assert first_line.startswith("请查看这张胸部 X 线图像，判断图中是否存在可见的"), f"Inconsistent CXR prompt: {sid}"


def test_provenance_matches_all_mentx_grounding_samples():
    prov_path = DEFAULT_DATA_DIR / "mentx_grounding" / "provenance.jsonl"
    prov = {json.loads(ln)["id"]: json.loads(ln) for ln in prov_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    all_ids = set()
    for task_cfg in select_tasks("mentx_grounding"):
        task = LoadedTask.load(task_cfg, DEFAULT_DATA_DIR)
        all_ids.update(task.samples.keys())
    assert set(prov.keys()) == all_ids


def test_external_benchmarks_metadata_only():
    # medsg is prepared directly from official Task1-8.json (9,630q) without bundled images
    assert not (DEFAULT_DATA_DIR / "medsg" / "images").exists(), "medsg should not bundle external images"
    assert not (DEFAULT_DATA_DIR / "medsg" / "samples.jsonl").exists(), "medsg should be prepared from official 9,630q release"


def test_mentx_grounding_no_duplicate_images_or_degenerate_boxes():
    from PIL import Image
    seen_sha = set()
    t2_clusters = set()
    for task_cfg in select_tasks("mentx_grounding"):
        task = LoadedTask.load(task_cfg, DEFAULT_DATA_DIR)
        for sid, sample in task.samples.items():
            for img_info in sample["images"]:
                sha = img_info["sha256"]
                assert sha not in seen_sha, f"Duplicate image SHA-256 in {sid}: {img_info['path']}"
                seen_sha.add(sha)
                with Image.open(task.media_dir / img_info["path"]) as im:
                    assert im.mode == "RGB", f"Non-RGB image in {sid}: {im.mode}"
            ref = task.references[sid]
            if task_cfg.name == "t1_localization":
                for lesion in ref["golden"].get("lesions", []):
                    x1, y1, x2, y2 = lesion["bbox"]
                    assert (x2 - x1) >= 10 and (y2 - y1) >= 10, f"Degenerate tiny GT box in {sid}: {lesion['bbox']}"
            elif task_cfg.name == "t2_followup":
                cid = str(ref.get("cluster", ""))
                assert cid and cid not in t2_clusters, f"Duplicate T2 patient cluster {cid} in {sid}"
                t2_clusters.add(cid)
