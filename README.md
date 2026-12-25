<p align="center">
  <img src="assets/mentx_logo.png" alt="MentX" width="120" />
</p>

<h1 align="center">MentX-MedEval</h1>

<p align="center">
  <b>A Modular Open-Source Evaluation Framework for Medical Multimodal AI</b><br>
  MentX Team
</p>

<p align="center">
  🌐 <a href="https://mentx.com/">Website</a> &nbsp;|&nbsp;
  💻 <a href="https://github.com/MentX-MedAI/MentX-MedGround-9B">MentX-MedGround-9B (GitHub)</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/MentX-MedAI/MentX-MedGround-9B">Model (HF)</a> &nbsp;|&nbsp;
  📊 <a href="https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench">Dataset (HF)</a> &nbsp;|&nbsp;
  ⚖️ <a href="LICENSE">Apache-2.0</a> &nbsp;|&nbsp;
  🌍 <b>English</b> / <a href="README_CN.md">简体中文</a>
</p>

---

## Overview

**`MentX-MedEval`** (Apache-2.0) is a modular, pure-code evaluation framework developed by the [MentX](https://mentx.com/) team for standardized, reproducible medical multimodal benchmarking.

Its inaugural module, **`grounding/`**, provides a unified OpenAI-compatible inference, deterministic parsing, scoring, and visual error-analysis pipeline for medical visual grounding and longitudinal follow-up—supporting any OpenAI-compatible serving backend (`vLLM`, `SGLang`, or hosted APIs). Additional clinical evaluation modules will be added under the same architecture.

### Supported Benchmarks (`grounding/`)

| Benchmark | CLI Key | Data Source | Core Metrics |
|---|---|---|---|
| **[`MentX-Grounding-Bench`](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench)** | `mentx_grounding` | Auto-downloaded via `--hf-repo` | T1 `Overall F1@0.50`, `Specificity`; T2 `Joint Acc@0.50`, `Direction Acc` |
| **`MedSG-Bench`** | `medsg` | Local `--medsg-dir` | `mIoU`, `ACC@0.50` |
| **External OOD Clinical Cohorts** | `external_ood` | Local `--data-dir` (2D images + masks) | Hungarian 1-to-1 `mIoU`, `F1@0.50` |

> **Repository Separation**: `MentX-MedEval` contains **code only** (Apache-2.0, zero bundled benchmark images). The model repo ([`MentX-MedAI/MentX-MedGround-9B`](https://github.com/MentX-MedAI/MentX-MedGround-9B)), model weights ([HF](https://huggingface.co/MentX-MedAI/MentX-MedGround-9B)), and benchmark dataset ([`MentX-MedAI/MentX-Grounding-Bench`](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench), CC BY-NC-SA 4.0) are hosted in separate repositories.

---

## Installation

```bash
git clone https://github.com/MentX-MedAI/MentX-MedEval.git
cd MentX-MedEval
pip install -e ".[hf]"
```

Or install directly without cloning:

```bash
pip install "mentx-medeval[hf] @ git+https://github.com/MentX-MedAI/MentX-MedEval.git"
```

---

## Quick Start

### 1. Evaluate on `MentX-Grounding-Bench` (0-step auto-download)

```bash
mentx-grounding-eval run \
  --benchmark mentx_grounding \
  --hf-repo MentX-MedAI/MentX-Grounding-Bench \
  --base-url http://127.0.0.1:8000/v1 \
  --model MentX-MedGround-9B \
  --enable-thinking --max-tokens 16384 \
  --out outputs/my_run
```

### 2. Evaluate on `MedSG-Bench` or External OOD Clinical Cohorts

For complete data preparation, directory layout, scoring rules, CLI flags, and one-command multi-benchmark evaluation across all 3 benchmarks, see **[`grounding/README.md`](grounding/README.md)**.

### 3. CLI Subcommands

| Subcommand | Description |
|---|---|
| `mentx-grounding-eval run` | End-to-end inference + scoring + HTML visual report |
| `mentx-grounding-eval infer` | Run OpenAI-compatible inference only (with resume & fingerprint cache) |
| `mentx-grounding-eval score` | Re-score saved prediction JSONL without re-running inference |
| `mentx-grounding-eval report` | Generate interactive HTML case-inspection report with GT/Pred overlays |
| `mentx-grounding-eval validate` | Verify dataset schema, image readability, and SHA-256 checksums |

---

## Repository Structure

```text
MentX-MedEval/
├── .github/workflows/ci.yml    # Automated pytest CI
├── LICENSE                     # Apache-2.0 (code only)
├── pyproject.toml              # Package metadata (mentx-medeval)
├── assets/
│   └── mentx_logo.png
└── grounding/
    ├── README.md               # One-stop setup & usage guide for all 3 benchmarks
    ├── cli.py                  # run | infer | score | report | prepare | validate
    ├── client.py               # OpenAI-compatible runner (resume, fingerprint cache, retries)
    ├── parsing.py              # Unified JSON / thinking-tag / bbox parser
    ├── report.py               # Visual HTML error-analysis report generator
    ├── benchmarks/             # mentx_grounding.py, medsg.py, external_ood.py, registry.py
    ├── configs/                # mentx_grounding.yaml, medsg.yaml, external_ood.yaml
    └── tests/                  # Unit & dataset integrity tests
```

---

## Testing & Dataset Validation

```bash
# Run unit tests
pytest -v grounding/tests/

# Validate MentX-Grounding-Bench integrity (382/382 SHA-256)
mentx-grounding-eval validate \
  --benchmark mentx_grounding \
  --data-dir /path/to/MentX-Grounding-Bench \
  --check-sha256
```

---

## License

- **Evaluation Framework (`MentX-MedEval`)**: [Apache License 2.0](LICENSE)
- **Model (`MentX-MedGround-9B`)**: [Apache License 2.0](https://huggingface.co/MentX-MedAI/MentX-MedGround-9B/blob/main/LICENSE)
- **Dataset (`MentX-Grounding-Bench`)**: [CC BY-NC-SA 4.0](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench/blob/main/LICENSE) (Non-Commercial Research Only)
