"""Unified CLI for MentX-MedEval: run | infer | score | report | prepare | validate."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .benchmarks import registry
from .client import run_task_inference
from .config import BENCHMARK_ORDER, select_tasks
from .io import LoadedTask, file_sha256, resolve_data_dir, write_jsonl
from .media import resolve_image_path
from .prepare import prepare_external_images, prepare_medsg_official
from .report import generate_html_report


def _add_common_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=Path, default=None, help="Local dataset root (default: ./data)")
    parser.add_argument("--hf-repo", default=None, help="Optional HuggingFace dataset repo ID to download")
    parser.add_argument("--media-dir", type=Path, default=None, help="Optional override for image root directory")


def _parse_headers_and_extra_body(args: argparse.Namespace) -> tuple[dict[str, str], dict[str, Any] | None]:
    headers: dict[str, str] = {}
    key = getattr(args, "api_key", "") or os.environ.get("OPENAI_API_KEY", "")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    for h in getattr(args, "header", None) or []:
        if ":" not in h:
            raise ValueError(f"Invalid --header format (expected 'Key: Value'): {h!r}")
        k, v = h.split(":", 1)
        headers[k.strip()] = v.strip()
    extra_body = None
    raw_eb = getattr(args, "extra_body", None)
    if raw_eb:
        extra_body = json.loads(raw_eb)
        if not isinstance(extra_body, dict):
            raise ValueError("--extra-body must be a JSON object")
    return headers, extra_body


def cmd_infer(args: argparse.Namespace) -> int:
    mentx_data_dir = resolve_data_dir(args.data_dir, args.hf_repo)
    ext_data_dir = resolve_data_dir(args.data_dir, None)
    headers, extra_body = _parse_headers_and_extra_body(args)
    task_list = select_tasks(args.benchmark, args.tasks)

    total = failed = 0
    for task_cfg in task_list:
        data_dir = mentx_data_dir if task_cfg.benchmark == "mentx_grounding" else ext_data_dir
        task = LoadedTask.load(task_cfg, data_dir, media_override=args.media_dir)
        n, bad = run_task_inference(
            task,
            base_url=args.base_url,
            model=args.model,
            out_dir=args.out,
            headers=headers,
            workers=args.workers,
            timeout=args.timeout,
            retries=args.retries,
            limit=args.limit,
            plain=args.plain,
            no_proxy=args.no_proxy,
            verify_sha256=not args.skip_sha256,
            enable_thinking=True if args.enable_thinking else None,
            max_tokens=args.max_tokens if args.max_tokens is not None else (16384 if args.enable_thinking else None),
            extra_body=extra_body,
        )
        total += n
        failed += bad

    if failed:
        print(f"Completed with {failed} failed item(s). Re-run the same command to resume.", file=sys.stderr)
        return 1
    print(f"Inference complete: {total} items.")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    data_dir = resolve_data_dir(args.data_dir, args.hf_repo)
    task_list = select_tasks(args.benchmark, args.tasks)

    reports_by_benchmark: dict[str, dict[str, dict]] = {}
    scored_any = False

    for task_cfg in task_list:
        ans_path = args.answers / f"{task_cfg.name}.jsonl"
        if not ans_path.is_file():
            print(f"Skipping {task_cfg.name}: {ans_path} not found")
            continue
        task = LoadedTask.load(task_cfg, data_dir, media_override=args.media_dir)
        answers = task.read_answers(ans_path)
        res = registry.score_task(task, answers, medsg_coord_mode=getattr(args, 'medsg_coord_mode', 'norm1000'))
        out_folder = args.out / task_cfg.name
        out_folder.mkdir(parents=True, exist_ok=True)
        write_jsonl(out_folder / "per_item.jsonl", res["rows"])
        (out_folder / "metrics.json").write_text(
            json.dumps(res["report"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        reports_by_benchmark.setdefault(task_cfg.benchmark, {})[task_cfg.name] = res["report"]
        scored_any = True
        verdict = res["report"].get("primary_scores") or {"scored": False, "status": res["report"]["status"]}
        print(f"[{task_cfg.benchmark}/{task_cfg.name}] {json.dumps(verdict, ensure_ascii=False)}")

    if not scored_any:
        print("No answer files found to score.", file=sys.stderr)
        return 1

    summary = {
        bm: registry.summarize_benchmark(bm, reps)
        for bm, reps in reports_by_benchmark.items()
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0



def cmd_report(args: argparse.Namespace) -> int:
    data_dir = resolve_data_dir(args.data_dir, args.hf_repo)
    out = generate_html_report(
        args.answers,
        args.results,
        data_dir,
        args.out,
        benchmark=args.benchmark,
        limit_per_task=args.limit,
        media_override=args.media_dir,
    )
    print(f"Generated HTML report: {out}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    data_dir = resolve_data_dir(args.data_dir, args.hf_repo)
    task_list = select_tasks(args.benchmark, args.tasks)
    errors = 0
    for task_cfg in task_list:
        task = LoadedTask.load(task_cfg, data_dir, media_override=args.media_dir)
        present = missing = bad_hash = 0
        for s in task.samples.values():
            for im in s["images"]:
                p = resolve_image_path(im["path"], task.media_dir)
                if not p.is_file():
                    missing += 1
                    continue
                present += 1
                if args.check_sha256 and im.get("sha256") and file_sha256(p) != im["sha256"]:
                    bad_hash += 1
        print(
            f"[{task_cfg.benchmark}/{task_cfg.name}] samples={len(task.samples)} "
            f"refs={len(task.references)} imgs_present={present} imgs_missing={missing} bad_sha256={bad_hash}"
        )
        if bad_hash or (args.require_images and missing):
            errors += 1
    return 1 if errors else 0



def cmd_prepare(args: argparse.Namespace) -> int:
    data_dir = resolve_data_dir(args.data_dir, args.hf_repo)
    if args.benchmark == "medsg":
        pstyle = getattr(args, "medsg_prompt_style", "official") or "official"
        if pstyle == "auto":
            pstyle = "official"
        n_q, missing = prepare_medsg_official(
            args.source_dir, data_dir, copy_files=args.copy, prompt_style=pstyle
        )
        print(f"[medsg/official-full] questions={n_q}, missing_images={missing}")
        return 0 if missing == 0 else 1
    prepared, missing, bad_hash = prepare_external_images(
        args.benchmark, args.source_dir, data_dir, copy_files=args.copy
    )
    print(f"[{args.benchmark}] prepared={prepared}, missing={missing}, sha256_mismatch={bad_hash}")
    return 0 if (missing == 0 and bad_hash == 0) else 1



def _benchmark_images_ready(benchmark: str, data_dir: Path, media_override: Path | None) -> bool:
    try:
        tasks = select_tasks(benchmark)
    except ValueError:
        return False
    for tcfg in tasks:
        if not (data_dir / tcfg.samples).is_file():
            return False
        task = LoadedTask.load(tcfg, data_dir, media_override=media_override)
        if not task.samples:
            return False
        first_sample = next(iter(task.samples.values()))
        for im in first_sample.get("images", []):
            if not resolve_image_path(im["path"], task.media_dir).is_file():
                return False
    return True


def cmd_run(args: argparse.Namespace) -> int:
    """End-to-end pipeline: (optional prepare) -> validate -> infer -> score -> report.

    With --benchmark auto (default): always runs mentx_grounding, plus medsg whenever
    --medsg-dir is provided or its images are already prepared locally.
    """
    out_root: Path = args.out
    answers_dir = out_root / "answers"
    results_dir = out_root / "results"
    mentx_data_dir = resolve_data_dir(args.data_dir, args.hf_repo)
    ext_data_dir = resolve_data_dir(args.data_dir, None)

    # 1. Resolve MedSG preset up front and auto-prepare external benchmarks if directories are provided
    from .benchmarks.medsg import resolve_medsg_preset
    medsg_style, medsg_cmode = resolve_medsg_preset(
        args.model,
        getattr(args, "medsg_prompt_style", "auto"),
        getattr(args, "medsg_coord_mode", "auto"),
    )

    medsg_dir = args.medsg_dir or (args.source_dir if args.benchmark == "medsg" else None)
    if args.source_dir is not None and args.benchmark != "medsg":
        raise ValueError("Use --medsg-dir when running multiple benchmarks (or set --benchmark medsg)")

    for bm, sdir in (("medsg", medsg_dir),):
        if sdir is not None:
            prep_args = argparse.Namespace(
                benchmark=bm,
                source_dir=sdir,
                copy=args.copy,
                data_dir=ext_data_dir,
                hf_repo=None,
                media_dir=args.media_dir,
                medsg_prompt_style=medsg_style,
            )
            rc = cmd_prepare(prep_args)
            if rc != 0:
                return rc

    # 2. Decide which benchmarks to run
    if args.benchmark == "auto":
        selected_bms: list[str] = ["mentx_grounding"]
        if medsg_dir is not None or _benchmark_images_ready("medsg", ext_data_dir, args.media_dir):
            selected_bms.append("medsg")
        if _benchmark_images_ready("external_ood", ext_data_dir, args.media_dir):
            selected_bms.append("external_ood")
        print(f"[run/auto] selected benchmarks: {', '.join(selected_bms)}", flush=True)
    elif args.benchmark == "all":
        selected_bms = list(BENCHMARK_ORDER)
    else:
        selected_bms = [args.benchmark]

    # 3. Validate, infer, score across selected benchmarks (merging into one unified summary.json)
    any_inf_err = False
    reports_by_benchmark: dict[str, dict[str, dict]] = {}
    headers, extra_body = _parse_headers_and_extra_body(args)

    for bm in selected_bms:
        bm_tasks = args.tasks if len(selected_bms) == 1 else None
        bm_data_dir = mentx_data_dir if bm == "mentx_grounding" else ext_data_dir
        if not args.skip_validate:
            val_args = argparse.Namespace(
                benchmark=bm,
                tasks=bm_tasks,
                check_sha256=not args.skip_sha256,
                require_images=True,
                data_dir=bm_data_dir,
                hf_repo=None,
                media_dir=args.media_dir,
            )
            rc = cmd_validate(val_args)
            if rc != 0:
                return rc

        for task_cfg in select_tasks(bm, bm_tasks):
            task = LoadedTask.load(task_cfg, bm_data_dir, media_override=args.media_dir)
            _, bad = run_task_inference(
                task,
                base_url=args.base_url,
                model=args.model,
                out_dir=answers_dir,
                headers=headers,
                workers=args.workers,
                timeout=args.timeout,
                retries=args.retries,
                limit=args.limit,
                plain=args.plain,
                no_proxy=args.no_proxy,
                verify_sha256=not args.skip_sha256,
                enable_thinking=True if args.enable_thinking else None,
                max_tokens=args.max_tokens if args.max_tokens is not None else (16384 if args.enable_thinking else None),
                extra_body=extra_body,
            )
            if bad:
                any_inf_err = True

            ans_path = answers_dir / f"{task_cfg.name}.jsonl"
            answers = task.read_answers(ans_path)
            score_target = task
            if args.limit and args.limit > 0 and task.references:
                kept_ids = set(list(task.samples.keys())[: args.limit])
                score_target = LoadedTask(
                    config=task.config,
                    data_dir=task.data_dir,
                    media_dir=task.media_dir,
                    samples={k: v for k, v in task.samples.items() if k in kept_ids},
                    references={k: v for k, v in task.references.items() if k in kept_ids},
                )
            res = registry.score_task(score_target, answers, medsg_coord_mode=medsg_cmode)
            out_folder = results_dir / task_cfg.name
            out_folder.mkdir(parents=True, exist_ok=True)
            write_jsonl(out_folder / "per_item.jsonl", res["rows"])
            (out_folder / "metrics.json").write_text(
                json.dumps(res["report"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            reports_by_benchmark.setdefault(bm, {})[task_cfg.name] = res["report"]
            verdict = res["report"].get("primary_scores") or {"scored": False, "status": res["report"]["status"]}
            print(f"[{bm}/{task_cfg.name}] {json.dumps(verdict, ensure_ascii=False)}", flush=True)

    # 4. Write unified multi-benchmark summary.json
    summary = {bm: registry.summarize_benchmark(bm, reps) for bm, reps in reports_by_benchmark.items()}
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


    # 5. Visual HTML report
    if not args.no_report:
        rep_bm = selected_bms[0] if len(selected_bms) == 1 else "all"
        out = generate_html_report(
            answers_dir,
            results_dir,
            ext_data_dir,
            out_root / "report.html",
            mentx_data_dir=mentx_data_dir,
            benchmark=rep_bm,
            limit_per_task=args.report_limit,
            media_override=args.media_dir,
        )
        print(f"Generated HTML report: {out}")

    return 1 if any_inf_err else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mentx-grounding-eval", description="MentX-MedEval unified benchmark CLI")
    sub = parser.add_subparsers(dest="command", required=True)


    p_run = sub.add_parser("run", help="End-to-end evaluation: (prepare) -> validate -> infer -> score -> report")
    p_run.add_argument("--base-url", required=True)
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--benchmark", choices=["auto", "all", *BENCHMARK_ORDER, "external_ood"], default="auto", help="auto: mentx_grounding + any prepared/provided medsg")
    p_run.add_argument("--tasks", nargs="+", default=None, help="Specific task names")
    p_run.add_argument("--out", type=Path, default=Path("outputs/run"), help="Output run directory")
    p_run.add_argument("--medsg-dir", type=Path, default=None, help="Official MedSG-Bench root dir (auto-prepares & runs MedSG-Bench alongside MentX-Grounding-Bench)")
    p_run.add_argument("--medsg-prompt-style", default="auto", help="MedSG prompt template: auto|official|qwen_vl|qwen_bbox2d|internvl2|json_1000|pixel_box")
    p_run.add_argument("--medsg-coord-mode", default="auto", choices=('auto', 'norm1000', 'pixel'), help="MedSG coordinate mode: auto|norm1000|pixel")
    p_run.add_argument("--source-dir", type=Path, default=None, help="Alias for single-benchmark prepare when --benchmark is medsg")
    p_run.add_argument("--copy", action="store_true", help="Copy files instead of symlinking during prepare")
    p_run.add_argument("--workers", type=int, default=32)
    p_run.add_argument("--timeout", type=float, default=1800.0)
    p_run.add_argument("--retries", type=int, default=2)
    p_run.add_argument("--limit", type=int, default=0)
    p_run.add_argument("--api-key", default="")
    p_run.add_argument("--header", action="append", default=None, help="Extra HTTP header 'Key: Value' (repeatable)")
    p_run.add_argument("--extra-body", default=None, help="Extra JSON object merged into /chat/completions request body")
    p_run.add_argument("--plain", action="store_true", help="Send only standard OpenAI parameters")
    p_run.add_argument("--enable-thinking", action="store_true", help="Override config to enable model thinking mode")
    p_run.add_argument("--max-tokens", type=int, default=None, help="Override config max_tokens (e.g. 16384 for thinking mode)")
    p_run.add_argument("--no-proxy", action="store_true", help="Bypass HTTP(S)_PROXY for local vLLM/SGLang")
    p_run.add_argument("--skip-sha256", action="store_true", help="Skip SHA-256 verification")
    p_run.add_argument("--skip-validate", action="store_true", help="Skip pre-inference dataset validation")
    p_run.add_argument("--no-report", action="store_true", help="Skip HTML visual report generation")
    p_run.add_argument("--report-limit", type=int, default=250, help="Max items per task in HTML report (default: 250; 0=all)")
    _add_common_data_args(p_run)
    p_run.set_defaults(func=cmd_run)

    p_inf = sub.add_parser("infer", help="Run inference against an OpenAI-compatible endpoint")
    p_inf.add_argument("--base-url", required=True)
    p_inf.add_argument("--model", required=True)
    p_inf.add_argument("--benchmark", choices=["all", *BENCHMARK_ORDER, "external_ood"], default="all")
    p_inf.add_argument("--tasks", nargs="+", default=None, help="Specific task names")
    p_inf.add_argument("--out", type=Path, default=Path("answers"))
    p_inf.add_argument("--workers", type=int, default=32)
    p_inf.add_argument("--timeout", type=float, default=1800.0)
    p_inf.add_argument("--retries", type=int, default=2)
    p_inf.add_argument("--limit", type=int, default=0)
    p_inf.add_argument("--api-key", default="")
    p_inf.add_argument("--header", action="append", default=None, help="Extra HTTP header 'Key: Value' (repeatable)")
    p_inf.add_argument("--extra-body", default=None, help="Extra JSON object merged into /chat/completions request body")
    p_inf.add_argument("--plain", action="store_true", help="Send only standard OpenAI parameters")
    p_inf.add_argument("--enable-thinking", action="store_true", help="Override config to enable model thinking mode")
    p_inf.add_argument("--max-tokens", type=int, default=None, help="Override config max_tokens (e.g. 16384 for thinking mode)")
    p_inf.add_argument("--no-proxy", action="store_true", help="Bypass HTTP(S)_PROXY for local vLLM/SGLang")
    p_inf.add_argument("--skip-sha256", action="store_true", help="Skip SHA-256 verification before sending")
    _add_common_data_args(p_inf)
    p_inf.set_defaults(func=cmd_infer)

    p_sc = sub.add_parser("score", help="Score model answers deterministically")
    p_sc.add_argument("answers", type=Path, help="Directory containing <task>.jsonl")
    p_sc.add_argument("--out", type=Path, default=Path("results"))
    p_sc.add_argument("--benchmark", choices=["all", *BENCHMARK_ORDER, "external_ood"], default="all")
    p_sc.add_argument("--tasks", nargs="+", default=None)
    _add_common_data_args(p_sc)
    p_sc.add_argument("--medsg-coord-mode", default="norm1000", choices=('norm1000', 'pixel'), help="MedSG coordinate mode: norm1000|pixel")
    p_sc.set_defaults(func=cmd_score)

    p_rep = sub.add_parser("report", help="Generate offline HTML visual audit report")
    p_rep.add_argument("--answers", type=Path, required=True)
    p_rep.add_argument("--results", type=Path, required=True)
    p_rep.add_argument("--out", type=Path, default=Path("report.html"))
    p_rep.add_argument("--benchmark", choices=["all", *BENCHMARK_ORDER, "external_ood"], default="all")
    p_rep.add_argument("--limit", type=int, default=0, help="Max items per task in report (0=all)")
    _add_common_data_args(p_rep)
    p_rep.set_defaults(func=cmd_report)

    p_val = sub.add_parser("validate", help="Validate dataset manifests, schemas, and image SHA-256 hashes")
    p_val.add_argument("--benchmark", choices=["all", *BENCHMARK_ORDER, "external_ood"], default="all")
    p_val.add_argument("--tasks", nargs="+", default=None)
    p_val.add_argument("--check-sha256", action="store_true", default=True)
    p_val.add_argument("--require-images", action="store_true", default=True, help="Fail if any image is missing (default: enabled)")
    p_val.add_argument("--allow-missing-images", dest="require_images", action="store_false", help="Allow missing images during manifest-only validation")
    _add_common_data_args(p_val)
    p_val.set_defaults(func=cmd_validate)


    p_prep = sub.add_parser("prepare", help="Prepare official MedSG-Bench local manifest & image links")
    p_prep.add_argument("--benchmark", choices=["medsg"], required=True)
    p_prep.add_argument("--source-dir", type=Path, required=True, help="Directory containing official benchmark images")
    p_prep.add_argument("--copy", action="store_true", help="Copy files instead of symlinking")
    p_prep.add_argument("--medsg-prompt-style", default="official", help="MedSG prompt template: official|qwen_vl|qwen_bbox2d|internvl2|json_1000|pixel_box")
    _add_common_data_args(p_prep)
    p_prep.set_defaults(func=cmd_prepare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
