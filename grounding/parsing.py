"""Shared response parsing utilities (JSON, <think> stripping, box validation)."""
from __future__ import annotations

import json
import math
import re
from typing import Any

THINK_TAG = re.compile(r"<think>.*?</think>", re.S | re.I)
CODE_FENCE = re.compile(r"```(?:json)?[ \t]*\n(.*?)\n```", re.S | re.I)


def strip_thinking(text: str) -> str:
    """Strip <think>...</think> blocks, prompt-prefixed </think>, unclosed <think>, and Kimi control tokens."""
    cleaned = THINK_TAG.sub("", text or "")
    lower = cleaned.lower()
    if "</think>" in lower:
        idx = lower.rfind("</think>")
        cleaned = cleaned[idx + len("</think>") :]
        lower = cleaned.lower()
    # Unclosed <think> means model never finished thinking -> no final answer after it
    if "<think>" in lower:
        idx = lower.find("<think>")
        cleaned = cleaned[:idx]
    # Kimi-K3.1-Pro delimiters: ...<|close|>think<|sep|><|open|>response<|sep|>JSON<|close|>response<|sep|><|close|>message<|sep|>
    if "<|open|>response<|sep|>" in cleaned:
        cleaned = cleaned.rsplit("<|open|>response<|sep|>", 1)[-1]
    elif "<|close|>think<|sep|>" in cleaned:
        cleaned = cleaned.rsplit("<|close|>think<|sep|>", 1)[-1]
    elif "<|open|>think<|sep|>" in cleaned:
        cleaned = cleaned.split("<|open|>think<|sep|>", 1)[0]
    cleaned = re.sub(r"<\|close\|>response<\|sep\|>.*$", "", cleaned, flags=re.S)
    cleaned = re.sub(r"<\|(?:open|close|sep|eot_id|im_end)\|>", "", cleaned)
    return cleaned.strip()


def _unique_pairs(entries):
    out = {}
    for k, v in entries:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _reject_nan(value):
    raise ValueError(f"invalid JSON constant {value!r}")


JSON_DECODER = json.JSONDecoder(object_pairs_hook=_unique_pairs, parse_constant=_reject_nan)


def parse_json_document(text: str, expected: type) -> Any:
    """Read a model-native MedSG value after reasoning has been removed."""
    for candidate in [text, *CODE_FENCE.findall(text)]:
        try:
            doc = JSON_DECODER.decode(candidate.strip())
        except (ValueError, RecursionError):
            continue
        if isinstance(doc, expected):
            return doc
    opener = "{" if expected is dict else "["
    for idx, ch in enumerate(text):
        if ch == opener:
            try:
                doc, _ = JSON_DECODER.raw_decode(text, idx)
            except (ValueError, RecursionError):
                continue
            if isinstance(doc, expected):
                return doc
    return None


def valid_box(box: Any, *, require_int: bool = False) -> bool:
    if not isinstance(box, list) or len(box) != 4:
        return False
    if require_int:
        if any(isinstance(v, bool) or not isinstance(v, int) for v in box):
            return False
    else:
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
            return False
    x1, y1, x2, y2 = box
    return 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000


def iou(a: list[float], b: list[float]) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
