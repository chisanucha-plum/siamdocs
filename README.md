# SiamDoc

**English** | [ภาษาไทย](README.th.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chisanucha-plum/siamdoc/blob/main/notebooks/siamdoc_colab_qlora.ipynb)

Structured Thai Document Extraction (image → strict JSON) via Vision-Language Model (VLM) Knowledge Distillation — distilling **Muse Glimmer 1.5 (30B)** (CoT + strict JSON) into **Qwen3-VL-4B / 8B** using QLoRA and deploying as **GGUF Q4_K_M** on an **NVIDIA RTX 5060 (8 GB VRAM)** via `llama.cpp`.

> Full research blueprint and pitfall checklist: [docs/blueprint.md](docs/blueprint.md)

## Scope

- **Tasks (Dual-Schema Multi-Task VLM):**
  1. `thai_doc`: Structured extraction of Thai financial documents (`tax_invoice`, `receipt`, `delivery_note`) via `configs/schema.json`.
  2. `code_grade`: Student coding assignment grading from **IDE/terminal screenshots** and **code files / PDF text** (hybrid input router — raw source code is passed as text, never rasterized) via `configs/schema_code_grade.json`.
- **Teacher:** `Muse Glimmer 1.5 (30B)` generating `<think>` (CoT) + `<json>` targets with task-specific rejection sampling.
- **Student:** `Qwen3-VL-4B-Instruct` (primary, fits comfortably in 8 GB VRAM) and `Qwen3-VL-8B-Instruct` (optional ablation).
- **Target Hardware (Inference):** NVIDIA RTX 5060 (8 GB VRAM) via `llama.cpp` (`Q4_K_M` LLM + `F16`/`Q8_0` `mmproj`).

## Repository Structure

```text
siamdoc/
├── configs/                # Schema, teacher distillation, QLoRA, and llama.cpp configs
├── data/
│   ├── raw/                # Raw document images (gitignored for PDPA safety)
│   ├── splits/             # Template-based train/val/test splits + split_audit.json
│   ├── distilled/          # Teacher raw/filtered outputs + rejection_stats.json
│   └── scripts/            # Split, teacher distillation, and rejection sampling scripts
├── train/                  # Qwen3-VL dataset collator, QLoRA trainer, LoRA merge, GGUF export
├── eval/                   # Thai normalizer, F1/Hungarian metrics, llama.cpp benchmark, runner
├── report/                 # 3–5 page LaTeX technical report skeleton, figures/, tables/
├── docs/blueprint.md       # Full independent research blueprint
└── tests/                  # Unit tests (normalizer, schema, split leakage, filter, metrics)
```

## Quickstart

```bash
# 1. Install base + dev dependencies
pip install -e ".[dev]"

# 2. Run unit tests
make test

# 3. Create template-based splits (zero template overlap across train/val/test)
python data/scripts/make_splits.py --manifest data/raw/manifest.jsonl --out-dir data/splits

# 4. Distill 30B teacher outputs & apply rejection sampling
export TEACHER_BASE_URL="http://localhost:8000/v1"
export TEACHER_API_KEY="YOUR_KEY"
make distill
make filter

# 5. Train QLoRA student (recommended on 16–24 GB GPU)
pip install -e ".[train]"
make train-4b

# 6. Merge LoRA & export GGUF Q4_K_M + mmproj F16
make merge BASE_MODEL=Qwen/Qwen3-VL-4B-Instruct ADAPTER_DIR=outputs/qwen3vl_4b_siamdoc MERGED_DIR=merged/qwen3vl_4b_siamdoc
bash train/export_gguf.sh merged/qwen3vl_4b_siamdoc outputs/gguf /path/to/llama.cpp

# 7. Validate & push release artifacts to Hugging Face Hub
pip install -e ".[hub]"
python train/push_to_hub.py --folder outputs/gguf --repo-id chisanucha-plum/siamdoc-qwen3vl-4b-gguf --artifact-type gguf --dry-run

# 8. Evaluate on unseen test templates & benchmark RTX 5060 (8 GB VRAM)
make eval RUN_NAME=qwen3vl_4b_direct_json
```

## Benchmark Results (Template)

| Model | Params / Quant | Mode | Field-level Micro-F1 (%) ↑ | Line-Item F1 (%) ↑ | Strict JSON Validity (%) ↑ | Median TTFT (ms) ↓ | Peak VRAM (GB) ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Muse Glimmer 1.5** *(Teacher)* | 30B (API / BF16) | CoT + JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(Zero-shot)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(SiamDoc Distilled)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(SiamDoc Distilled)* | 4B / Q4_K_M | CoT + JSON | — | — | — | — | — |
| **Qwen3-VL-8B** *(Zero-shot)* | 8B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **Qwen3-VL-8B** *(SiamDoc Distilled)* | 8B / Q4_K_M | Direct JSON | — | — | — | — | — |

> Report **Unconstrained** and **Constrained (GBNF JSON Schema)** validity separately so grammar enforcement does not mask distillation gains.

## References

- [llama.cpp](https://github.com/ggml-org/llama.cpp) — 2-pass VLM GGUF conversion (`--mmproj`), `llama-quantize`, `llama-server`
- [Hugging Face Model Cards](https://huggingface.co/docs/hub/model-cards) & [Upload Guide](https://huggingface.co/docs/huggingface_hub/guides/upload)
- [PyThaiNLP](https://pythainlp.org/) — Thai Unicode/vowel/tone normalization (`pythainlp.util.normalize`)
- [SciPy](https://docs.scipy.org/) — Hungarian matching (`scipy.optimize.linear_sum_assignment`)

## Privacy & License

- **PDPA Notice:** Raw Thai financial documents (`data/raw/*`) are gitignored by default. Never commit real customer tax IDs, signatures, or invoices without anonymization/consent.
- **Code License:** Apache-2.0 ([LICENSE](LICENSE))
- **Dataset Metadata License:** CC-BY-4.0 (when released separately)
