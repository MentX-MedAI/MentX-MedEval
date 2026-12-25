# `grounding/` — One-Stop Data Setup & Evaluation Guide

This module is the first evaluation suite released under **`MentX-MedEval`**, providing a unified, one-command pipeline (`validate → infer → score → report`) for **medical visual grounding**.

To keep `MentX-MedEval` lightweight and strictly **Apache-2.0**, no third-party medical images or prompts are bundled in this code repository. Follow the steps below to run any of the three supported offline benchmarks.

---

## Overview of Supported Benchmarks

| Benchmark | CLI Name | Data Acquisition | Setup Effort | Primary Offline Metrics |
|---|---|---|---|---|
| **[`MentX-Grounding-Bench`](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench)** | `mentx_grounding` | Auto-downloaded via `--hf-repo` | **0-step (auto)** | T1 `Overall F1@0.50`, `Specificity`; T2 `Joint Acc@0.50`, `Direction Acc` |
| **[`MedSG-Bench`](https://huggingface.co/datasets/MedSG-Bench/MedSG-Bench)** | `medsg` | Download the eight tasks from Hugging Face (9,630 questions) | **1-step (`--medsg-dir`)** | `mIoU`, `ACC@0.50`, per-task breakdown (Tasks 1–8) |
| **External OOD Clinical Cohorts** | `external_ood` | Download public datasets & build local JSONL manifest (`mask_to_bboxes`) | **1-step (`--data-dir`)** | `dataset_mean_miou`, `dataset_mean_f1_at_0_50`, `acc_at_0_50`, per-dataset breakdown |

---

## 1. `MentX-Grounding-Bench` (Zero-Setup Auto-Download)

Hosted on HuggingFace Datasets at [`MentX-MedAI/MentX-Grounding-Bench`](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench) (298 questions / 382 standardized 8-bit RGB PNGs, CC BY-NC-SA 4.0).

```bash
# One-command evaluation (auto-downloads from HuggingFace, verifies 382 SHA-256 hashes, infers & scores)
mentx-grounding-eval run \
  --benchmark mentx_grounding \
  --hf-repo MentX-MedAI/MentX-Grounding-Bench \
  --base-url http://127.0.0.1:8000/v1 \
  --model MentX-MedGround-9B \
  --enable-thinking --max-tokens 16384 \
  --out outputs/mentx_run
```

If you have already cloned the dataset locally, replace `--hf-repo ...` with `--data-dir /path/to/MentX-Grounding-Bench`.

---

### Scoring Rules (`mentx_grounding`)

The scorer strips marked reasoning and accepts at most one enclosing Markdown code fence around a single complete JSON object. T1 requires `{"lesions":[{"bbox":[x1,y1,x2,y2]}]}` with `[0, 1000]` integers (`{"lesions":[]}` for explicit negatives); any invalid, missing, or errored T1 answer counts as 1 false positive and misses all reference lesions. T2 requires exact keys `图1病灶框`, `图2病灶框`, `方向` (`增大|缩小|稳定|无法判断`), and `理由` (nonempty); invalid T2 answers score 0 on both metrics.

## 2. `MedSG-Bench` (Full 9,630q Official Suite)

1. Download `Task1.json` through `Task8.json` and the eight matching ZIP files from the [MedSG-Bench task directory](https://huggingface.co/datasets/MedSG-Bench/MedSG-Bench/tree/main/MedSG-Bench). Extract the archives so that `Task1/` through `Task8/` sit alongside the JSON files. Each task directory should contain its images directly.
2. Set `--medsg-dir` to the folder containing the JSON files and task directories. The command prepares all 9,630 questions, links the images, runs inference, and scores the results.

```bash
mentx-grounding-eval run \
  --benchmark medsg \
  --medsg-dir /path/to/MedSG-Bench \
  --base-url http://127.0.0.1:8000/v1 \
  --model MentX-MedGround-9B \
  --enable-thinking --max-tokens 16384 \
  --out outputs/medsg_run
```

> **Tip**: Run `MentX-Grounding-Bench` and `MedSG-Bench` together in one command with `--benchmark auto --hf-repo MentX-MedAI/MentX-Grounding-Bench --medsg-dir /path/to/MedSG-Bench`.

---

MedSG extracts a single box in model-native formats after stripping reasoning and scores on a preselected coordinate scale (`norm1000` for published comparisons; `pixel` requires explicit selection).

## 3. External OOD Clinical Cohorts (`external_ood`)

Evaluates out-of-domain clinical grounding across 6 held-out external cohorts via Hungarian 1-to-1 matched **`mIoU`** and **`F1@0.50`** (`sum(IoU) / max(|pred|, |gt|)` per sample, macro-averaged across datasets).

The OOD scorer accepts bracketed `[x1, y1, x2, y2]` boxes or one comma-separated integer quadruple per line (`0 <= x1 < x2 <= 1000`, `0 <= y1 < y2 <= 1000`); negative images require explicit `[]`.

### 3.1 Public Upstream Datasets

Download the upstream datasets under their respective licenses:

| Cohort Name | Modality & Target | Queries | Upstream Source / DOI |
|---|---|---:|---|
| `Coronary_Angiography_ISR` | Coronary X-ray Angiography (DSA) | 50 | [Zenodo (`10.5281/zenodo.18887160`)](https://doi.org/10.5281/zenodo.18887160) |
| `Cesarean_Scar_Defect` | Transvaginal Ultrasound | 100 | [Zenodo (`10.5281/zenodo.17789273`)](https://doi.org/10.5281/zenodo.17789273) |
| `MMOTU` | Ovarian tumor ultrasound (2D, binary masks) | 1,469 | [Zenodo (`10.5281/zenodo.21128657`)](https://doi.org/10.5281/zenodo.21128657) |
| `RCC-AID` | Renal Cell Carcinoma CT | 3,573 | [MELBA Paper (`10.59275/j.melba.2026-2dg2`)](https://doi.org/10.59275/j.melba.2026-2dg2) / [Zenodo (`20719257`)](https://zenodo.org/records/20719257) |
| `FAR-POLYP-SEG` | Colonoscopy Polyp Endoscopy | 432 | [Zenodo (`10.5281/zenodo.20284781`)](https://doi.org/10.5281/zenodo.20284781) |
| `MR-US_Prostate_Holdout` | Prostate MRI & Ultrasound | 5,265 | [Zenodo (`10.5281/zenodo.19414481`)](https://doi.org/10.5281/zenodo.19414481) |

### 3.2 Deterministic GT Box Derivation & Directory Layout

For segmentation-mask cohorts, ground-truth bounding boxes are derived deterministically via `grounding/benchmarks/external_ood.py::mask_to_bboxes(mask_path)` (extracting each connected component's tight bounding box normalized to `[0, 1000]`). Place the resulting `samples.jsonl`, `references.jsonl`, and `images/` under `<data_dir>/external_ood/`:

```text
<data_dir>/external_ood/
├── images/            # 2D clinical images referenced by samples.jsonl
├── samples.jsonl      # Question prompts & relative image paths
└── references.jsonl   # Normalized [0, 1000] ground-truth bounding boxes
```

Manifest JSONL schema:

```json
// <data_dir>/external_ood/samples.jsonl
{"id": "mmotu_0001_q1", "dataset": "MMOTU", "source_sample_id": "mmotu_0001", "images": [{"path": "images/MMOTU/0001.png"}], "question": "Locate all instances of ovarian tumor..."}

// <data_dir>/external_ood/references.jsonl
{"id": "mmotu_0001_q1", "dataset": "MMOTU", "source_sample_id": "mmotu_0001", "golden": {"bboxes": [[120, 240, 480, 610]]}}
```

> **Aggregation**: Include `source_sample_id` so the scorer averages queries belonging to the same source sample first, then averages across source samples within each cohort, and finally macro-averages equally across the 6 cohorts (`dataset_mean_miou`). Omitting `source_sample_id` falls back to per-query averaging by `id`.

### 3.3 One-Command Run

```bash
mentx-grounding-eval run \
  --benchmark external_ood \
  --data-dir /path/to/data_dir \
  --base-url http://127.0.0.1:8000/v1 \
  --model MentX-MedGround-9B \
  --enable-thinking --max-tokens 16384 \
  --out outputs/ood_run
```

> **Published Comparison Budgets**: Both models are evaluated with greedy decoding (`temperature=0.0`). `MentX-MedGround-9B` uses Thinking mode (`--enable-thinking --max-tokens 16384`), while base `Qwen3.5-9B` uses the default Non-Thinking budget (`max_tokens=2048`, `--enable-thinking` omitted).

---

## 4. Useful Flags & Troubleshooting

- **Resume interrupted runs**: Re-run the exact same command with the same `--out` directory; completed items are automatically cached and skipped.
- **Standalone validation**: `mentx-grounding-eval validate --benchmark mentx_grounding --data-dir /path/to/MentX-Grounding-Bench --check-sha256`
- **Local vLLM / SGLang behind corporate proxy**: Add `--no-proxy` to bypass `HTTP(S)_PROXY`.
- **Unit tests**: Run `pytest -v grounding/tests/` from the repository root.
