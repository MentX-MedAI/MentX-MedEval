import json

from PIL import Image
import pytest

from grounding import cli, client
from grounding.io import write_jsonl
from grounding.report import _extract_boxes_for_display


@pytest.mark.parametrize("command,benchmark", [
    ("infer", "mentx_grounding"), ("run", "mentx_grounding"),
    ("run", "auto"), ("run", "medsg"),
])
def test_cli_dataset_roots(tmp_path, monkeypatch, command, benchmark):
    # Simulate a cached HF snapshot and separately prepared external benchmarks.
    hf, ext, out = (tmp_path / name for name in ("hf", "external", "out"))
    for task in cli.select_tasks("all"):
        root = hf if task.benchmark == "mentx_grounding" else ext
        image = root / task.media_root / "sample.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32)).save(image)
        row = {"id": "1", "question": "Q", "images": [{"path": "sample.png"}]}
        if task.name == "t2_followup":
            row["images"] *= 2
        write_jsonl(root / task.samples, [row])
        if task.references:
            box = [100, 100, 200, 200]
            golden = {"medsg": box, "t1_localization": {"lesions": []},
                      "t2_followup": {"bbox_1": box, "bbox_2": box,
                                      "delta_mm": 0, "delta_percent": 0}}[task.name]
            write_jsonl(root / task.references, [
                {"id": "1", "region": "brain", "golden": golden, "group": "T1"}
            ])
    monkeypatch.setattr(cli, "resolve_data_dir", lambda root, repo: hf if repo else root)
    monkeypatch.setattr(client, "send_chat_request", lambda *a, **kw: (
        {"output": '{"lesions":[]}', "finish_reason": "stop"}, None, False))
    rc = cli.main([command, "--benchmark", benchmark, "--model", "example",
                   "--hf-repo", "test/bench", "--data-dir", str(ext),
                   "--out", str(out), "--base-url", "http://localhost:1/v1",
                   "--enable-thinking", "--max-tokens", "16384"])
    assert rc == 0
    if command == "run":
        assert (out / "report.html").is_file()
        scores = json.loads((out / "results/summary.json").read_text())
        assert set(scores) == (set(cli.BENCHMARK_ORDER) if benchmark == "auto" else {benchmark})
    else:
        assert (out / "t1_localization.jsonl").is_file()


def test_medsg_display_target():
    box = [1, 2, 3, 4]
    ref = {"golden": box, "target_image_index": 2}
    gt, pred = _extract_boxes_for_display("medsg", ref, json.dumps(box))
    assert gt == pred == {2: [box]}


@pytest.mark.parametrize("raw", ['[1,2,"3",4]', '[true,0,4,4]', '[{}, {}, {}, {}]'])
def test_medsg_malformed_coordinates(raw):
    from grounding.benchmarks.medsg import _extract_single_box

    assert _extract_single_box(raw) is None
