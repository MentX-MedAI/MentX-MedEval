"""Dispatch scoring and benchmark-level summaries across the release benchmarks."""
from __future__ import annotations

from typing import Any

from ..io import LoadedTask
from . import external_ood, medsg, mentx_grounding

SCORERS = {
    "mentx_grounding": mentx_grounding.score_task,
    "medsg": medsg.score_task,
    "external_ood": external_ood.score_task,
}


def score_task(task: LoadedTask, answers: dict[str, dict], *, medsg_coord_mode: str = "norm1000") -> dict[str, Any]:
    fn = SCORERS.get(task.config.benchmark)
    if fn is None:
        raise ValueError(f"Unknown benchmark {task.config.benchmark!r}")
    if task.config.benchmark == "medsg":
        return fn(task, answers, coord_mode=medsg_coord_mode)
    return fn(task, answers)


def summarize_benchmark(benchmark: str, task_reports: dict[str, dict]) -> dict[str, Any]:
    if benchmark == "medsg":
        rep = task_reports["medsg"]
        return {
            "questions": rep["questions"],
            **rep["primary_scores"],
            "reference_scores": rep["reference_scores"],
            "by_task": rep["by_task"],
        }
    if benchmark == "mentx_grounding":
        out: dict[str, Any] = {}
        if "t1_localization" in task_reports:
            t1 = task_reports["t1_localization"]
            out["t1_localization"] = {
                "questions": t1["questions"],
                **t1["primary_scores"],
                "by_region": t1["by_region"],
            }
        if "t2_followup" in task_reports:
            t2 = task_reports["t2_followup"]
            out["t2_followup"] = {
                "questions": t2["questions"],
                **t2["primary_scores"],
                **t2["reference_scores"],
            }
        return out
    if benchmark == "external_ood":
        rep = task_reports["external_ood"]
        return {
            "questions": rep["questions"],
            **rep["primary_scores"],
            "by_dataset": rep["by_dataset"],
        }
    raise ValueError(f"Unknown benchmark {benchmark!r}")
