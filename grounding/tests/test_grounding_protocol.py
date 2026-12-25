import json
import pytest

from grounding.benchmarks.mentx_grounding import parse_localization, parse_followup, _score_t1_item
from grounding.report import _extract_boxes_for_display

B = [0, 10, 300, 1000]
OK = json.dumps({"lesions": [{"bbox": B}]})
REF = {"id": "a", "region": "ct", "is_positive": True, "golden": {"lesions": [{"bbox": B}, {"bbox": [500, 500, 600, 600]}]}}


@pytest.mark.parametrize("text", [OK, "notes</think>" + OK, "<think>test</think>\n```json\n" + OK + "\n```", "```\n" + OK + "\n```"])
def test_valid_wrappers(text):
    assert parse_localization(text) == [B]
    assert _extract_boxes_for_display("t1_localization", REF, text)[1] == {0: [B]}


@pytest.mark.parametrize("text", [
    "", OK[:-1], OK + OK, "notes " + OK, OK + " notes", "```json\n" + OK,
    '{"lesions":[],"lesions":[]}', "[]", "未见病灶", OK.replace("bbox", "bbox_2d"),
    OK.replace("bbox", "box_2d"), json.dumps([{"bbox": B}]), json.dumps({"lesions": [B]}),
    json.dumps({"lesions": [{"bbox": B}, None]}), json.dumps({"lesions": [{"bbox": B, "label": "x"}]}),
    *[json.dumps({"lesions": [{"bbox": b}]}) for b in
      [[0.0, 0, 10, 10], [False, 0, 5, 5], [-1, 1, 5, 5], [0, 0, 8, 1001], [1, 2, 1, 3], [B]]],
])
def test_invalid_answer_counts_once(text):
    row = _score_t1_item(REF, {"output": text})
    assert not row["format_ok"] and row["predicted_boxes"] == 1
    assert row["hits_050"] == 0 and row["reference_boxes"] == 2
    assert _extract_boxes_for_display("t1_localization", REF, text)[1] == {0: []}


def test_explicit_negative_and_errors():
    ref = dict(REF, is_positive=False, golden={"lesions": []})
    assert _score_t1_item(ref, {"output": '{"lesions":[]}'})["explicit_negative"]
    for ans in [None, {"output": ""}, {"output": OK, "error": "timeout"}, {"output": "未见病灶"}]:
        row = _score_t1_item(ref, ans)
        assert row["false_positive_boxes"] == 1 and not row["explicit_negative"]


def test_followup_schema():
    obj = {"方向": "稳定", "理由": "大小相近", "图1病灶框": B, "图2病灶框": None}
    assert parse_followup("analysis</think>```json\n" + json.dumps(obj) + "\n```") == obj
    for bad in [{"方向": "stable"}, {"方向": []}, {"理由": " "}, {"图1病灶框": [B]}, {"extra": 1}]:
        assert parse_followup(json.dumps({**obj, **bad})) is None
