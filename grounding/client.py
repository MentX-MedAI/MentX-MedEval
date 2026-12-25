"""OpenAI-compatible /chat/completions inference runner with resume & retry support."""
from __future__ import annotations

import hashlib
import http.client
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .io import LoadedTask, write_jsonl
from .media import encode_image_parts

STANDARD_OPENAI_FIELDS = {"temperature", "max_tokens", "top_p"}


def compute_request_fingerprint(
    sample: dict,
    *,
    model: str,
    generation: dict[str, Any],
    plain: bool,
    extra_body: dict[str, Any] | None,
) -> str:
    """Deterministic SHA-256 fingerprint binding answer cache to exact model, prompt, images, and generation config."""
    payload = {
        "model": model,
        "question": sample.get("question", ""),
        "images": [(img.get("path"), img.get("sha256")) for img in sample.get("images", [])],
        "generation": generation,
        "plain": plain,
        "extra_body": extra_body or {},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def build_request_body(
    sample: dict,
    media_dir: Path,
    model: str,
    generation: dict[str, Any],
    *,
    plain: bool = False,
    verify_sha256: bool = True,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct /chat/completions payload: images first, text prompt last, no system prompt."""
    content = encode_image_parts(sample, media_dir, verify_sha256=verify_sha256)
    content.append({"type": "text", "text": sample["question"]})

    gen = dict(generation)
    enable_thinking = gen.pop("enable_thinking", None)
    gen = {k: v for k, v in gen.items() if v is not None}
    if plain:
        gen = {k: v for k, v in gen.items() if k in STANDARD_OPENAI_FIELDS}

    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        **gen,
    }
    if not plain and enable_thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    if extra_body:
        for k, v in extra_body.items():
            if isinstance(v, dict) and isinstance(body.get(k), dict):
                body[k] = {**body[k], **v}
            else:
                body[k] = v
    return body


def send_chat_request(
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
    opener: urllib.request.OpenerDirector,
) -> tuple[dict | None, str | None, bool]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        return None, f"http_{exc.code}", exc.code == 429 or exc.code >= 500
    except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
        return None, f"network_{type(exc).__name__}", True

    try:
        first = json.loads(raw)["choices"][0]
        msg = first["message"]
        output = msg.get("content")
        if output is not None and not isinstance(output, str):
            raise TypeError("content is not a string")
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return None, f"invalid_response_{type(exc).__name__}", False

    row: dict[str, Any] = {"output": output or "", "finish_reason": first.get("finish_reason")}
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning:
        row["reasoning"] = reasoning
    return row, None, False


def _load_existing(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    last_nonempty = max((i for i, ln in enumerate(lines, 1) if ln.strip()), default=0)
    rows: dict[str, dict] = {}
    for i, ln in enumerate(lines, 1):
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
        except ValueError:
            if i == last_nonempty:
                break
            raise ValueError(f"{path}:{i}: invalid JSON")
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            rows[row["id"]] = row
    return rows


def run_task_inference(
    task: LoadedTask,
    *,
    base_url: str,
    model: str,
    out_dir: Path,
    headers: dict[str, str],
    workers: int = 16,
    timeout: float = 600.0,
    retries: int = 2,
    limit: int = 0,
    plain: bool = False,
    no_proxy: bool = False,
    verify_sha256: bool = True,
    enable_thinking: bool | None = None,
    max_tokens: int | None = None,
    extra_body: dict[str, Any] | None = None,
) -> tuple[int, int]:
    """Run inference for a single task and write <out_dir>/<task.name>.jsonl."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if no_proxy else urllib.request.build_opener()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{task.config.name}.jsonl"
    existing = _load_existing(out_path)

    pool = list(task.samples.values())
    if limit > 0:
        pool = pool[:limit]

    base_gen = dict(task.config.generation)
    if enable_thinking is not None:
        base_gen["enable_thinking"] = enable_thinking
    if max_tokens is not None:
        base_gen["max_tokens"] = max_tokens

    fingerprints: dict[str, str] = {}
    for s in pool:
        fingerprints[s["id"]] = compute_request_fingerprint(
            s,
            model=model,
            generation=base_gen,
            plain=plain,
            extra_body=extra_body,
        )

    todo = [
        s
        for s in pool
        if s["id"] not in existing
        or existing[s["id"]].get("error")
        or (existing[s["id"]].get("fingerprint") is not None and existing[s["id"]].get("fingerprint") != fingerprints[s["id"]])
    ]
    print(f"[{task.config.benchmark}/{task.config.name}] total={len(pool)}, to_run={len(todo)}", flush=True)

    url = base_url.rstrip("/") + "/chat/completions"

    def _run_one(sample: dict) -> dict:
        gen_cfg = dict(task.config.generation)
        if enable_thinking is not None:
            gen_cfg["enable_thinking"] = enable_thinking
        if max_tokens is not None:
            gen_cfg["max_tokens"] = max_tokens
        body = build_request_body(
            sample,
            task.media_dir,
            model,
            gen_cfg,
            plain=plain,
            verify_sha256=verify_sha256,
            extra_body=extra_body,
        )
        row: dict[str, Any] = {}
        for attempt in range(retries + 1):
            res, err, retryable = send_chat_request(url, body, headers, timeout, opener)
            if err is None and res is not None:
                row = res
                break
            if not retryable or attempt == retries:
                row = {"output": "", "error": err}
                break
            time.sleep(min(2 ** attempt, 8))
        return {"id": sample["id"], "fingerprint": fingerprints[sample["id"]], **row}

    with out_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=workers) as ex:
        for row in ex.map(_run_one, todo):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            existing[row["id"]] = row

    order = {sid: idx for idx, sid in enumerate(task.samples.keys())}
    kept = sorted(existing.values(), key=lambda r: order.get(r["id"], len(order)))
    write_jsonl(out_path, kept)
    failed = sum(1 for r in kept if r.get("error"))
    print(f"[{task.config.benchmark}/{task.config.name}] done={len(kept) - failed}/{len(kept)}, failed={failed}", flush=True)
    return len(kept), failed
