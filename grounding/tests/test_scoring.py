from pathlib import Path

from grounding.benchmarks import medsg, mentx_grounding
from grounding.config import TaskConfig
from grounding.io import LoadedTask


def test_medsg_single_score():
    cfg = TaskConfig("medsg", "medsg", "medsg/samples.jsonl", "medsg/references.jsonl", "medsg")
    task = LoadedTask(
        config=cfg,
        data_dir=Path("."),
        media_dir=Path("."),
        samples={"T1_1": {"id": "T1_1"}, "T1_2": {"id": "T1_2"}},
        references={
            "T1_1": {"id": "T1_1", "group": "T1", "golden": [100, 100, 200, 200], "scoring_options": {"deduplicate_identical_boxes": True}},
            "T1_2": {"id": "T1_2", "group": "T1", "golden": [100, 100, 200, 200], "scoring_options": {"deduplicate_identical_boxes": True}},
        },
    )
    answers = {
        "T1_1": {"id": "T1_1", "output": "[100, 100, 200, 200]"},
        "T1_2": {"id": "T1_2", "output": "<think>ok</think>```json\n[100, 100, 200, 200]\n```"},
    }
    res = medsg.score_task(task, answers)
    assert set(res["report"]["primary_scores"]) == {"mean_iou", "acc_at_0_30", "acc_at_0_50", "acc_at_0_70"}
    assert res["report"]["primary_scores"]["mean_iou"] == 100.0


def test_mentx_grounding_t1_unified_scoring():
    cfg = TaskConfig("mentx_grounding", "t1_localization", "s", "r", "m")
    task = LoadedTask(
        config=cfg,
        data_dir=Path("."),
        media_dir=Path("."),
        samples={"chest_xray_0001": {"id": "chest_xray_0001"}, "chest_xray_0002": {"id": "chest_xray_0002"}},
        references={
            "chest_xray_0001": {
                "id": "chest_xray_0001",
                "region": "chest_xray",
                "modality": "Chest X-ray",
                "is_positive": True,
                "golden": {"lesions": [{"bbox": [100, 100, 200, 200]}]},
            },
            "chest_xray_0002": {
                "id": "chest_xray_0002",
                "region": "chest_xray",
                "modality": "Chest X-ray",
                "is_positive": False,
                "golden": {"lesions": []},
            },
        },
    )
    answers = {
        "chest_xray_0001": {"id": "chest_xray_0001", "output": '{"lesions": [{"bbox": [100, 100, 200, 200]}]}'},
        "chest_xray_0002": {"id": "chest_xray_0002", "output": '{"lesions": []}'},
    }
    res = mentx_grounding.score_t1(task, answers)
    assert res["report"]["primary_scores"]["f1_at_0_50"] == 100.0
    assert res["report"]["primary_scores"]["mean_iou"] == 100.0
    assert res["report"]["primary_scores"]["specificity"] == 100.0
    assert "strict_specificity" not in res["report"]["primary_scores"]



def test_p0_t1_negative_edge_cases_and_overall_f1():
    cfg = TaskConfig("mentx_grounding", "t1_localization", "s", "r", "m")
    task = LoadedTask(
        config=cfg,
        data_dir=Path("."),
        media_dir=Path("."),
        samples={f"id_{i}": {"id": f"id_{i}"} for i in range(6)},
        references={
            "id_0": {"id": "id_0", "region": "chest_ct", "modality": "Chest CT", "is_positive": True, "golden": {"lesions": [{"bbox": [100, 100, 200, 200]}]}},
            "id_1": {"id": "id_1", "region": "chest_ct", "modality": "Chest CT", "is_positive": False, "golden": {"lesions": []}},
            "id_2": {"id": "id_2", "region": "chest_ct", "modality": "Chest CT", "is_positive": False, "golden": {"lesions": []}},
            "id_3": {"id": "id_3", "region": "chest_ct", "modality": "Chest CT", "is_positive": False, "golden": {"lesions": []}},
            "id_4": {"id": "id_4", "region": "chest_ct", "modality": "Chest CT", "is_positive": False, "golden": {"lesions": []}},
            "id_5": {"id": "id_5", "region": "chest_ct", "modality": "Chest CT", "is_positive": False, "golden": {"lesions": []}},
        },
    )
    answers = {
        "id_0": {"id": "id_0", "output": '{"lesions": [{"bbox": [100, 100, 200, 200]}]}'},
        "id_1": {"id": "id_1", "output": '{"lesions": []}'},  # ONLY true negative
        "id_2": {"id": "id_2", "output": '{"lesions": [null]}'},
        "id_3": {"id": "id_3", "output": '{"lesions": ["可见肿瘤"]}'},
        "id_4": {"id": "id_4", "output": '未见骨折，见肺结节'},
        "id_5": {"id": "id_5", "output": '{"lesions": [{"bbox": [10, 10, 50, 50]}]}'},  # 1 FP box
    }
    res = mentx_grounding.score_t1(task, answers)
    ps = res["report"]["primary_scores"]
    assert ps["specificity"] == 20.0  # only 1/5
    assert ps["f1_at_0_50"] == 100.0  # positive-only
    assert ps["overall_f1_at_0_50"] == 33.33  # 1 TP, 3 invalid answers, 1 valid FP
    assert ps["fp_per_negative_image"] == 0.8


def test_p1_t2_rejects_english_aliases_and_5key_conflict():
    cfg = TaskConfig("mentx_grounding", "t2_followup", "s", "r", "m")
    task = LoadedTask(
        config=cfg,
        data_dir=Path("."),
        media_dir=Path("."),
        samples={"f1": {"id": "f1"}, "f2": {"id": "f2"}, "f3": {"id": "f3"}},
        references={
            "f1": {"id": "f1", "golden": {"bbox_1": [100, 100, 200, 200], "bbox_2": [100, 100, 250, 250], "delta_mm": 5.0, "delta_percent": 25.0}},
            "f2": {"id": "f2", "golden": {"bbox_1": [100, 100, 200, 200], "bbox_2": [100, 100, 250, 250], "delta_mm": 5.0, "delta_percent": 25.0}},
            "f3": {"id": "f3", "golden": {"bbox_1": [100, 100, 200, 200], "bbox_2": [100, 100, 250, 250], "delta_mm": 5.0, "delta_percent": 25.0}},
        },
    )
    answers = {
        "f1": {"id": "f1", "output": '{"方向": "增大", "理由": "增大5mm", "图1病灶框": [100, 100, 200, 200], "图2病灶框": [100, 100, 250, 250]}'},
        "f2": {"id": "f2", "output": '{"direction": "enlarge", "reason": "bigger", "bbox_1": [100, 100, 200, 200], "bbox_2": [100, 100, 250, 250]}'},
        "f3": {"id": "f3", "output": '{"方向": "缩小", "direction": "增大", "理由": "x", "图1病灶框": [100, 100, 200, 200], "图2病灶框": [100, 100, 250, 250]}'},
    }
    res = mentx_grounding.score_t2(task, answers)
    by_id = {r["id"]: r for r in res["rows"]}
    assert by_id["f1"]["format_ok"] is True
    assert by_id["f2"]["format_ok"] is False
    assert by_id["f3"]["format_ok"] is False
    assert res["report"]["primary_scores"]["direction_acc"] == 33.33
    assert res["report"]["primary_scores"]["joint_acc_at_0_50"] == 33.33


def test_medsg_official_target_idx_and_multiformat_parsing():
    from grounding.benchmarks.medsg import _extract_single_box, resolve_medsg_preset
    from grounding.prepare import _infer_target_image_idx

    # Task 3/4/7 must pick the LAST ordinal ("third"/"fourth"), NOT "first"!
    it_t3 = {
        "images": ["a.png", "b.png", "c.png"],
        "question": "These images share one object in common(the object marked with red bounding box in the first image(<|box_start|>(88,13),(194,48)<|box_end|>). Recognize and locate this object in the third image.",
    }
    assert _infer_target_image_idx(3, it_t3) == 2

    it_t7 = {
        "images": ["a.png", "b.png", "c.png", "d.png"],
        "question": "For the area marked by the red bounding box in the first image, identify and locate the corresponding area in the fourth image.",
    }
    assert _infer_target_image_idx(7, it_t7) == 3

    # Multi-format parsing: (x1,y1),(x2,y2), <box>[[...]]</box>, {"bbox_2d": [...]}, multiple boxes
    box = _extract_single_box("(100,200),(300,400)")
    assert box == [100.0, 200.0, 300.0, 400.0]

    box = _extract_single_box("<box>[[10,20,30,40]]</box>")
    assert box == [10.0, 20.0, 30.0, 40.0]

    box = _extract_single_box('```json\n[{"bbox_2d": [50, 60, 150, 160], "label": "diff"}]\n```')
    assert box == [50.0, 60.0, 150.0, 160.0]

    box = _extract_single_box("<think>hmm</think>[[284, 443, 321, 476], [321, 476, 324, 482]]")
    assert box == [284.0, 443.0, 321.0, 476.0]

    # Presets
    assert resolve_medsg_preset("MentX-MedGround-9B") == ("official", "norm1000")
    assert resolve_medsg_preset("Sage-Med-Preview") == ("official", "norm1000")
    assert resolve_medsg_preset("Qwen2.5-VL-7B") == ("official", "pixel")
    assert resolve_medsg_preset("Qwen3.5-397B-A17B") == ("official", "norm1000")


def test_registry_forwards_medsg_coord_mode():
    """P0 regression: registry.score_task must forward medsg_coord_mode to medsg.score_task."""
    from pathlib import Path
    from grounding.benchmarks.registry import score_task as dispatch_score
    from grounding.config import TaskConfig
    from grounding.io import LoadedTask

    cfg = TaskConfig(benchmark="medsg", name="medsg", samples="s.jsonl", references="r.jsonl", media_root=".")
    # GT in norm1000 = [250, 250, 750, 750] on 400x400 image => pixel coords [100, 100, 300, 300]
    task = LoadedTask(
        config=cfg,
        data_dir=Path("."),
        media_dir=Path("."),
        samples={"m1": {"id": "m1", "subtask": "T1", "images": [{"path": "a.png", "width": 400, "height": 400}]}},
        references={"m1": {"id": "m1", "subtask": "T1", "golden": [250, 250, 750, 750], "golden_px": [100, 100, 300, 300]}},
    )
    answers = {"m1": {"id": "m1", "output": "(100, 100), (300, 300)"}}
    rep_pixel = dispatch_score(task, answers, medsg_coord_mode="pixel")["report"]["primary_scores"]
    rep_norm = dispatch_score(task, answers, medsg_coord_mode="norm1000")["report"]["primary_scores"]
    assert rep_pixel["mean_iou"] > 99.0, f"Expected pixel coord_mode match, got {rep_pixel}"
    assert rep_norm["mean_iou"] < 15.0, f"Expected norm1000 mismatch on pixel output, got {rep_norm}"


def test_medsg_thinking_is_not_part_of_the_final_answer():
    ref = {"id": "q", "golden": [10, 20, 30, 40], "task": "Task1"}
    for prefix in ("text</think>", "<think>[0,0,1,1]</think>"):
        row = medsg.score_item(ref, {"output": prefix + "(10,20),(30,40)"})
        assert row["format_ok"] and row["iou"] == 1.0
    assert medsg._extract_single_box("<think>[10,20,30,40]") is None

def test_medsg_failed_output_has_no_credit():
    import pytest
    ref = {"id": "q", "golden": [1, 2, 3, 4]}
    answer = {"output": "[1,2,3,4]", "error": "failed"}
    row = medsg.score_item(ref, answer)
    assert row["status"] == "run_error" and row["iou"] == 0 and row["pred_box"] is None
    with pytest.raises(ValueError):
        medsg.score_item(ref, answer, coord_mode="unknown")
