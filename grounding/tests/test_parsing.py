from grounding.parsing import (
    strip_thinking,
    valid_box,
)


def test_strip_thinking():
    raw = "<think>reasoning here</think>\n{\"lesions\": []}"
    assert strip_thinking(raw) == '{"lesions": []}'


def test_valid_box():
    assert valid_box([0, 0, 1000, 1000])
    assert not valid_box([100, 100, 100, 200])
    assert not valid_box([-1, 0, 100, 200])
    assert not valid_box([0, 0, 1001, 200])


def test_strip_thinking_closing_think_only():
    assert strip_thinking('reasoning [1,2,3,4]\n</think>\n{"lesions": []}') == '{"lesions": []}'


def test_strip_thinking_kimi_control_tokens():
    assert strip_thinking('{"lesions": []}<|close|>response<|sep|>') == '{"lesions": []}'


def test_strip_thinking_kimi_think_response():
    raw = 'I think [1,2,3,4].<|close|>think<|sep|><|open|>response<|sep|>{"lesions": [{"bbox": [10,20,30,40]}]}<|close|>response<|sep|><|close|>message<|sep|>'
    assert strip_thinking(raw) == '{"lesions": [{"bbox": [10,20,30,40]}]}'


def test_localization_final_object_only():
    from grounding.benchmarks.mentx_grounding import parse_localization as parse
    body = '{"lesions":[{"bbox":[10,20,30,40]}]}'
    for prefix in ("", "text</think>", "<think>[1,2,3,4]</think>"):
        assert parse(prefix + "```json\n" + body + "\n```") == [[10,20,30,40]]
    assert parse('{"lesions":[]}') == []
    for bad in (body[:-1], body + " text", body + "</think>", "<think>" + body,
                "<|open|>think<|sep|>" + body, body.replace("bbox", "bbox_2d"),
                body.replace("bbox", "box_2d"), body.replace("10", "10.5"),
                body.replace("10", "true"), body.replace('"bbox"', '"label":"x","bbox"'),
                '{"lesions":[[10,20,30,40]]}', '{"lesions":[{}]}', '{"lesions":[null]}',
                '{"lesions":[],"lesions":[]}', '[[10,20,30,40]]', 'no lesions'):
        assert parse(bad) is None
