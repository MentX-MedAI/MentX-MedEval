"""Benchmark protocol configuration loader."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PKG_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_DIR = PKG_ROOT / "configs"
DEFAULT_DATA_DIR = Path("data")

BENCHMARK_ORDER = ("mentx_grounding", "medsg")


@dataclass(frozen=True)
class TaskConfig:
    benchmark: str
    name: str
    samples: str
    references: str | None
    media_root: str
    generation: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkConfig:
    name: str
    description: str
    tasks: dict[str, TaskConfig]


def load_benchmark_config(name: str, config_dir: Path | None = None) -> BenchmarkConfig:
    cfg_dir = config_dir or DEFAULT_CONFIG_DIR
    path = cfg_dir / f"{name}.yaml"
    if not path.is_file():
        raise ValueError(f"Unknown benchmark {name!r}: config not found at {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    tasks = {}
    for task_name, t in raw["tasks"].items():
        tasks[task_name] = TaskConfig(
            benchmark=raw["benchmark"],
            name=task_name,
            samples=t["samples"],
            references=t.get("references"),
            media_root=t["media_root"],
            generation=dict(t.get("generation") or {}),
        )
    return BenchmarkConfig(
        name=raw["benchmark"],
        description=raw.get("description", ""),
        tasks=tasks,
    )


def select_tasks(
    benchmark: str = "all",
    tasks: list[str] | None = None,
    config_dir: Path | None = None,
) -> list[TaskConfig]:
    benchmarks = BENCHMARK_ORDER if benchmark == "all" else (benchmark,)
    loaded = [load_benchmark_config(b, config_dir) for b in benchmarks]
    all_tasks = {t.name: t for cfg in loaded for t in cfg.tasks.values()}
    if not tasks:
        return list(all_tasks.values())
    unknown = [t for t in tasks if t not in all_tasks]
    if unknown:
        raise ValueError(f"Unknown task(s): {', '.join(unknown)}. Available: {', '.join(all_tasks)}")
    return [all_tasks[t] for t in tasks]
