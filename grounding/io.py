"""JSONL reading/writing and dataset loading (local directory or HuggingFace Hub)."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import DEFAULT_DATA_DIR, TaskConfig


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl_dict(path: Path) -> dict[str, dict]:
    """Read a JSONL file into {id: row}, enforcing unique non-empty string IDs."""
    rows: dict[str, dict] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
        item_id = row.get("id") if isinstance(row, dict) else None
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError(f"{path}:{line_no}: missing non-empty string 'id'")
        if item_id in rows:
            raise ValueError(f"{path}:{line_no}: duplicate id {item_id!r}")
        rows[item_id] = row
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    """Atomically write JSONL rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, path)


def resolve_data_dir(data_dir: Path | None = None, hf_repo: str | None = None) -> Path:
    """Resolve local data directory, optionally downloading from HuggingFace Hub."""
    if hf_repo:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required for --hf-repo. Install via: pip install 'mentx-medeval[hf]'"
            ) from exc
        local = snapshot_download(repo_id=hf_repo, repo_type="dataset")
        return Path(local)
    return (data_dir or DEFAULT_DATA_DIR).resolve()


@dataclass(frozen=True)
class LoadedTask:
    config: TaskConfig
    data_dir: Path
    media_dir: Path
    samples: dict[str, dict]
    references: dict[str, dict]

    @classmethod
    def load(
        cls,
        task_cfg: TaskConfig,
        data_dir: Path,
        media_override: Path | None = None,
    ) -> "LoadedTask":
        samples_path = data_dir / task_cfg.samples
        if not samples_path.is_file():
            raise FileNotFoundError(f"Samples file not found: {samples_path}")
        samples = read_jsonl_dict(samples_path)
        references: dict[str, dict] = {}
        if task_cfg.references:
            refs_path = data_dir / task_cfg.references
            if not refs_path.is_file():
                raise FileNotFoundError(f"References file not found: {refs_path}")
            references = read_jsonl_dict(refs_path)
            if samples.keys() != references.keys():
                raise ValueError(f"{task_cfg.name}: samples and references IDs do not match")
        media_dir = (media_override or (data_dir / task_cfg.media_root)).resolve()
        return cls(
            config=task_cfg,
            data_dir=data_dir,
            media_dir=media_dir,
            samples=samples,
            references=references,
        )

    def read_answers(self, path: Path) -> dict[str, dict]:
        rows = read_jsonl_dict(path)
        unknown = rows.keys() - self.samples.keys()
        if unknown:
            raise ValueError(f"{path}: unknown id(s): {', '.join(sorted(unknown)[:5])}")
        for row in rows.values():
            if not isinstance(row.get("output"), str):
                raise ValueError(f"{path}: {row['id']}: 'output' must be a string")
        return rows
