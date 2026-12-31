<p align="center">
  <img src="assets/logo.svg" width="96" alt="SiamDoc Logo" />
</p>

<h1 align="center">SiamDoc</h1>

<p align="center">
  <b>Dual-task Thai Vision-Language extraction &amp; coding-assignment grading for 8 GB GPUs.</b><br/>
  Fine-tuned <code>Qwen3-VL-4B</code> via QLoRA · Exported to <code>GGUF Q4_K_M</code> for <code>llama.cpp</code>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0F3D3E" alt="License" /></a>
  <img src="https://img.shields.io/badge/base-Qwen3--VL--4B-14B8A6" alt="Base Model" />
  <img src="https://img.shields.io/badge/deploy-llama.cpp%20%7C%20Q4__K__M-F59E0B" alt="GGUF Q4_K_M" />
  <a href="https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/siamdoc_colab_qlora.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Train in Colab" /></a>
  <a href="https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/eval_siamdoc_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Eval%20Benchmark-F9AB00?logo=googlecolab&logoColor=white" alt="Eval in Colab" /></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.th.md">ภาษาไทย</a>
</p>

---

## Overview

SiamDoc distills structured Thai understanding into a compact **~3.1 GB** GGUF bundle (`2.3 GB` LLM + `797 MB` `mmproj-f16`) that runs fully offline on an **NVIDIA RTX 5060 (8 GB VRAM)**:

- **`thai_doc`** — Tax invoices, receipts, and delivery notes → strict JSON ([schema_doc.json](configs/schema_doc.json))
- **`code_grade`** — Student IDE/terminal screenshots & source code/PDFs (hybrid text+image router) → rubric JSON + Thai feedback ([schema_code_grade.json](configs/schema_code_grade.json))

## Training Snapshot (Netra Baseline — `direct_json`)

Trained on **NVIDIA L4 (22 GB)** in `bf16`, `max_pixels=802816`, LoRA `r=16` (`33.08M` / `0.74%` trainable params), using 500 train / 60 val documents from [`botnick/Netra-Thai-Accounting-Synth`](https://huggingface.co/datasets/botnick/Netra-Thai-Accounting-Synth) (`CC BY-SA 4.0`, 100% Mod-11 Tax ID & schema verified).

| Epoch | Train Loss | Val Loss (60 docs) | Artifact |
| :---: | :---: | :---: | :--- |
| 1 | `0.0702` *(step 30)* | `0.0532` | — |
| 2 | `0.0373` *(step 60)* | `0.0414` | `checkpoint-64` |
| **3** | **`0.0247`** *(step 90)* | **`0.0402`** | `siamdoc-llm-Q4_K_M.gguf` (`2.3 GB`) + `mmproj-model-f16.gguf` (`797.4 MB`) |

> CoT distillation from **Muse Glimmer 1.5 (30B)** (`<think>` + `<json>`) is supported by `scripts/distill.py` and planned as the next comparison run.

## Benchmark Results

> Run the [Eval Colab notebook](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/eval_siamdoc_colab.ipynb) (or `scripts/eval.py` on RTX 5060) to populate these rows.

| Model | Params / Quant | Mode | Micro-F1 (%) ↑ | Line-Item F1 (%) ↑ | Strict JSON (%) ↑ | Median TTFT (ms) ↓ | Peak VRAM (GB) ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Muse Glimmer 1.5** *(Teacher)* | 30B / — | CoT + JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(Zero-shot)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **SiamDoc-4B** *(Unconstrained)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **SiamDoc-4B** *(GBNF Schema)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |

## Quickstart

```bash
# Install & run tests / lint
pip install -e ".[dev]"
make test && make lint

# Run locally on RTX 5060 (8 GB VRAM) with llama.cpp
llama-server -m siamdoc-llm-Q4_K_M.gguf --mmproj mmproj-model-f16.gguf \
  --jinja -c 4096 -ngl -1 -ctk q8_0 -ctv q8_0

# Evaluate predictions & publish to Hugging Face Hub
make eval RUN_NAME=qwen3vl_4b
python scripts/push_hub.py --folder outputs/gguf \
  --repo-id chisanucha-plum/siamdoc-qwen3vl-4b-gguf --artifact-type gguf --dry-run
```

## Project Layout

```text
├── assets/logo.svg        # Vector brand mark
├── configs/               # JSON schemas, distillation, QLoRA, and llama.cpp YAMLs
├── src/siamdoc/           # Library: io, normalizer, filters, metrics, dataset, bench
├── scripts/               # CLIs: prepare_netra, split, distill, filter, train, export, eval, push_hub
├── notebooks/             # Colab notebooks for QLoRA training & GGUF benchmarking
├── hub/MODEL_CARD.md      # Hugging Face Model Card template
├── report/                # LaTeX technical report (3–5 pages)
└── tests/                 # Focused pytest suite (11 tests)
```

## References

- [llama.cpp](https://github.com/ggml-org/llama.cpp) · [PyThaiNLP](https://pythainlp.org/) · [SciPy](https://docs.scipy.org/) · [HF Model Cards](https://huggingface.co/docs/hub/model-cards) · [HF Upload Guide](https://huggingface.co/docs/huggingface_hub/guides/upload)

## Privacy & License

Raw documents and student submissions are gitignored (`data/raw/*`, `data/splits/*`, `data/distilled/*`). Hash student IDs via `siamdoc.io.anonymize_student_id()`. Code is licensed under **Apache-2.0** ([LICENSE](LICENSE)); the Netra training subset follows **`CC BY-SA 4.0`**.
