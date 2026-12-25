"""Unit and CLI end-to-end tests for External OOD clinical grounding cohorts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from grounding import cli, client
from grounding.benchmarks import external_ood, registry
from grounding.config import TaskConfig
from grounding.io import LoadedTask, file_sha256, write_jsonl


def test_mask_to_bboxes_is_deterministic_and_supports_min_area(tmp_path: Path):
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[10:30, 20:60] = 255   # [100, 100, 300, 300]
    mask[60:80, 120:160] = 255 # [600, 600, 800, 800]
    mask[0:2, 0:2] = 255       # 4px small component
    p = tmp_path / "mask.png"
    Image.fromarray(mask).save(p)

    b1 = external_ood.mask_to_bboxes(p)
    b2 = external_ood.mask_to_bboxes(p)
    assert b1 == b2 and len(b1) == 3
    assert external_ood.mask_to_bboxes(p, min_area_px=16) == [[100, 100, 300, 300], [600, 600, 800, 800]]


def test_external_ood_parses_both_box_lines_and_json_with_source_sample_agg():
    cfg = TaskConfig(
        name="external_ood",
        benchmark="external_ood",
        samples="external_ood/samples.jsonl",
        references="external_ood/references.jsonl",
        media_root="external_ood",
    )
    task = LoadedTask(
        config=cfg,
        samples={
            "q1": {"id": "q1", "dataset": "RCC-AID", "source_sample_id": "src_1"},
            "q2": {"id": "q2", "dataset": "RCC-AID", "source_sample_id": "src_1"},
            "q3": {"id": "q3", "dataset": "MMOTU", "source_sample_id": "src_2"},
        },
        references={
            "q1": {"id": "q1", "dataset": "RCC-AID", "golden": {"bboxes": [[100, 100, 300, 300]]}},
            "q2": {"id": "q2", "dataset": "RCC-AID", "golden": {"bboxes": [[500, 500, 700, 700]]}},
            "q3": {"id": "q3", "dataset": "MMOTU", "golden": {"bboxes": [[200, 200, 400, 400]]}},
        },
        data_dir=Path("."),
        media_dir=Path("."),
    )
    answers = {
        "q1": {"id": "q1", "output": "<think>lesion seen</think>[100, 100, 300, 300]"},
        "q2": {"id": "q2", "output": "[0, 0, 50, 50]"},
        "q3": {"id": "q3", "output": "{\"lesions\": [{\"bbox\": [200, 200, 400, 400]}]}"},
    }
    res = registry.score_task(task, answers)
    rep = res["report"]
    assert rep["by_dataset"]["RCC-AID"]["source_samples"] == 1
    assert rep["by_dataset"]["RCC-AID"]["miou"] == 50.0
    assert rep["by_dataset"]["MMOTU"]["miou"] == 100.0
    assert rep["primary_scores"]["dataset_mean_miou"] == 75.0


def test_external_ood_cli_run_from_manifest(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    ood_dir = data_dir / "external_ood"
    (ood_dir / "images").mkdir(parents=True)
    img1 = ood_dir / "images/mmotu_1.png"
    img2 = ood_dir / "images/rcc_1.png"
    Image.new("RGB", (64, 64)).save(img1)
    Image.new("RGB", (64, 64)).save(img2)

    write_jsonl(ood_dir / "samples.jsonl", [
        {"id": "q1", "dataset": "MMOTU", "images": [{"path": "images/mmotu_1.png", "sha256": file_sha256(img1)}], "question": "Locate lesion."},
        {"id": "q2", "dataset": "RCC-AID", "images": [{"path": "images/rcc_1.png", "sha256": file_sha256(img2)}], "question": "Locate lesion."},
    ])
    write_jsonl(ood_dir / "references.jsonl", [
        {"id": "q1", "dataset": "MMOTU", "golden": {"bboxes": [[100, 100, 300, 300]]}},
        {"id": "q2", "dataset": "RCC-AID", "golden": {"bboxes": [[500, 500, 700, 700]]}},
    ])

    out_dir = tmp_path / "out"
    monkeypatch.setattr(client, "send_chat_request", lambda *a, **kw: (
        {"output": "[100, 100, 300, 300]", "finish_reason": "stop"}, None, False
    ))
    rc = cli.main([
        "run",
        "--benchmark", "external_ood",
        "--data-dir", str(data_dir),
        "--out", str(out_dir),
        "--base-url", "http://localhost:1/v1",
        "--model", "example",
        "--no-report",
    ])
    assert rc == 0
    summary = json.loads((out_dir / "results/summary.json").read_text(encoding="utf-8"))
    ood = summary["external_ood"]
    assert ood["questions"] == 2
    assert ood["by_dataset"]["MMOTU"]["miou"] == 100.0
    assert ood["by_dataset"]["RCC-AID"]["miou"] == 0.0
    assert ood["dataset_mean_miou"] == 50.0


def test_external_ood_report_display_boxes():
    from grounding.report import _extract_boxes_for_display

    gt, pred = _extract_boxes_for_display(
        "external_ood",
        {"golden": {"bboxes": [[100, 100, 300, 300]]}},
        "<think>ok</think>[110, 110, 290, 290]",
    )
    assert gt == {0: [[100, 100, 300, 300]]}
    assert pred == {0: [[110.0, 110.0, 290.0, 290.0]]}


def test_ood_unbracketed_coordinates():
    parse = external_ood.extract_pred_boxes
    assert parse("0, 1, 50, 60\n100,120,501,1000") == [[0, 1, 50, 60], [100, 120, 501, 1000]]
    assert parse("<think>0,0,3,4</think>1,2,3,4") == parse("[1,2,3,4]")
    for text in ("1,2,3", "box 1,2,3,4", "1,2,3,4,5", "1,2,3,1001", "3,2,1,4", "1.0,2,3,4",
                 "1,2,3,4\n0,0,0,0", "1,2,3,4\nnotes"):
        assert parse(text) == []


def test_negative_requires_explicit_empty_array():
    from types import SimpleNamespace
    task = SimpleNamespace(samples={"q": {"dataset": "negative"}},
                           references={"q": {"golden": []}},
                           config=SimpleNamespace(name="external_ood"))
    for answers, expected in [
        ({}, 0), ({"q": {"output": ""}}, 0), ({"q": {"output": "not a box"}}, 0),
        ({"q": {"output": "[]", "error": "timeout"}}, 0),
        ({"q": {"output": "<think>[]"}}, 0),
        ({"q": {"output": "[1,2,3,4]"}}, 0),
        ({"q": {"output": "[]"}}, 100),
        ({"q": {"output": "<think>[1,2,3,4]</think>[ ]"}}, 100),
    ]:
        result = external_ood.score_task(task, answers)["report"]["primary_scores"]
        assert result["dataset_mean_miou"] == result["dataset_mean_f1_at_0_50"] == expected
