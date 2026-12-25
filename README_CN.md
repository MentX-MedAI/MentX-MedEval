<p align="center">
  <img src="assets/mentx_logo.png" alt="MentX" width="120" />
</p>

<h1 align="center">MentX-MedEval</h1>

<p align="center">
  <b>面向医学多模态 AI 的模块化开源评测框架</b><br>
  缘启智慧（MentX）团队
</p>

<p align="center">
  🌐 <a href="https://mentx.com/">官网</a> &nbsp;|&nbsp;
  💻 <a href="https://github.com/MentX-MedAI/MentX-MedGround-9B">MentX-MedGround-9B 主仓</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/MentX-MedAI/MentX-MedGround-9B">模型权重</a> &nbsp;|&nbsp;
  📊 <a href="https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench">评测数据集</a> &nbsp;|&nbsp;
  ⚖️ <a href="LICENSE">Apache-2.0</a> &nbsp;|&nbsp;
  🌍 <a href="README.md">English</a> / <b>简体中文</b>
</p>

---

## 简介

**`MentX-MedEval`**（Apache-2.0）是 [缘启智慧（MentX）](https://mentx.com/) 团队开源的模块化、纯代码医学多模态评测框架，旨在提供统一、可复现的标准化医学 AI 评测基础设施。

首发模块 **`grounding/`** 面向医学影像定位与纵向随访任务，提供基于 OpenAI 兼容接口的统一推理调度（支持 `vLLM`、`SGLang` 与各类云端 API）、确定性解析、指标评分与可视化错例分析报告，后续将在同一架构下持续扩展更多临床评测模块。

### 支持的评测基准（`grounding/`）

| 基准名称 | CLI 标识 | 数据来源 | 核心评测指标 |
|---|---|---|---|
| **[`MentX-Grounding-Bench`](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench)** | `mentx_grounding` | `--hf-repo` 自动拉取 | T1 `Overall F1@0.50`、`Specificity`；T2 `Joint Acc@0.50`、`Direction Acc` |
| **`MedSG-Bench`** | `medsg` | 本地 `--medsg-dir` | `mIoU`、`ACC@0.50` |
| **外部 OOD 临床队列** | `external_ood` | 本地 `--data-dir`（2D 图像 + 分割掩码） | Hungarian 1-to-1 `mIoU`、`F1@0.50` |

> **仓库分离说明**：`MentX-MedEval` 为**纯代码仓库**（Apache-2.0，不含任何数据集原图）。模型主仓（[`MentX-MedAI/MentX-MedGround-9B`](https://github.com/MentX-MedAI/MentX-MedGround-9B)）、模型权重（[HuggingFace](https://huggingface.co/MentX-MedAI/MentX-MedGround-9B)）与评测数据集（[`MentX-MedAI/MentX-Grounding-Bench`](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench)，CC BY-NC-SA 4.0）均独立托管。

---

## 安装

```bash
git clone https://github.com/MentX-MedAI/MentX-MedEval.git
cd MentX-MedEval
pip install -e ".[hf]"
```

或直接通过 pip 安装：

```bash
pip install "mentx-medeval[hf] @ git+https://github.com/MentX-MedAI/MentX-MedEval.git"
```

---

## 快速上手

### 1. 一键评测 `MentX-Grounding-Bench`（自动从 HuggingFace 下载数据）

```bash
mentx-grounding-eval run \
  --benchmark mentx_grounding \
  --hf-repo MentX-MedAI/MentX-Grounding-Bench \
  --base-url http://127.0.0.1:8000/v1 \
  --model MentX-MedGround-9B \
  --enable-thinking --max-tokens 16384 \
  --out outputs/my_run
```

### 2. 评测 `MedSG-Bench` 与外部 OOD 临床队列

三套基准的数据准备、目录组织、统一评分规则、参数配置与联合评测说明请统一查阅 **[`grounding/README.md`](grounding/README.md)**。

### 3. CLI 子命令一览

| 子命令 | 功能说明 |
|---|---|
| `mentx-grounding-eval run` | 一键完成推理、评分与 HTML 可视化报告生成 |
| `mentx-grounding-eval infer` | 仅执行 OpenAI 兼容接口推理（支持断点续跑与指纹缓存） |
| `mentx-grounding-eval score` | 基于已保存的预测 JSONL 离线重算指标 |
| `mentx-grounding-eval report` | 生成带 GT/Pred 对比框的交互式 HTML 错例分析报告 |
| `mentx-grounding-eval validate` | 校验数据集格式、图像可读性与 SHA-256 完整性 |

---

## 仓库目录结构

```text
MentX-MedEval/
├── .github/workflows/ci.yml    # 自动化 pytest CI
├── LICENSE                     # Apache-2.0（仅代码）
├── pyproject.toml              # Python 包配置（mentx-medeval）
├── assets/
│   └── mentx_logo.png
└── grounding/
    ├── README.md               # 三套基准一站式数据准备与评测指南
    ├── cli.py                  # run | infer | score | report | prepare | validate
    ├── client.py               # OpenAI 兼容推理客户端（断点续跑 / 缓存 / 重试）
    ├── parsing.py              # 统一 JSON / thinking 标签 / 坐标框解析器
    ├── report.py               # HTML 可视化错例报告生成器
    ├── benchmarks/             # mentx_grounding.py, medsg.py, external_ood.py, registry.py
    ├── configs/                # mentx_grounding.yaml, medsg.yaml, external_ood.yaml
    └── tests/                  # 单元测试与数据集完整性测试
```

---

## 单元测试与数据集校验

```bash
# 运行纯代码仓单元测试
pytest -v grounding/tests/

# 校验 MentX-Grounding-Bench 数据集完整性（382/382 SHA-256）
mentx-grounding-eval validate \
  --benchmark mentx_grounding \
  --data-dir /path/to/MentX-Grounding-Bench \
  --check-sha256
```

---

## 许可协议

- **评测框架（`MentX-MedEval`）**：[Apache License 2.0](LICENSE)
- **模型权重（`MentX-MedGround-9B`）**：[Apache License 2.0](https://huggingface.co/MentX-MedAI/MentX-MedGround-9B/blob/main/LICENSE)
- **评测数据集（`MentX-Grounding-Bench`）**：[CC BY-NC-SA 4.0](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench/blob/main/LICENSE)（仅限非商业研究）
