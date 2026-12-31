# SiamDoc

**English** | [ภาษาไทย](README.th.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chisanucha-plum/siamdoc/blob/main/notebooks/siamdoc_colab_qlora.ipynb)

Dual-task Vision-Language Model (VLM) Knowledge Distillation — distilling **Muse Glimmer 1.5 (30B)** into **Qwen3-VL-4B / 8B** via QLoRA and deploying as **GGUF `Q4_K_M`** on an **NVIDIA RTX 5060 (8 GB VRAM)** via `llama.cpp`.

1. **`thai_doc`:** Thai financial documents (`tax_invoice`, `receipt`, `delivery_note`) → strict JSON (`configs/schema_doc.json`).
2. **`code_grade`:** Student coding submissions from **IDE/terminal screenshots** and **source code / PDF text** (hybrid router — code stays text, never rasterized) → rubric JSON + Thai feedback (`configs/schema_code_grade.json`).

## Repository Layout

```text
siamdoc/
├── configs/                # Schemas, distillation, QLoRA (4B/8B), and llama.cpp configs
├── src/siamdoc/            # Core library (io, normalizer, filters, metrics, dataset, bench)
├── scripts/                # Thin CLIs (split, distill, filter, train, export, eval, push_hub)
├── notebooks/              # Google Colab QLoRA + GGUF + Hub export notebook
├── hub/MODEL_CARD.md       # Hugging Face Hub Model Card template
├── report/                 # 3–5 page LaTeX technical report
├── data/                   # manifest.example.jsonl (raw/splits/distilled are gitignored)
├── docs/blueprint.md       # Initial research blueprint
└── tests/                  # Focused pytest suite (doc pipeline, code grade, release)
```

## Quickstart

```bash
pip install -e ".[dev]"
make test && make lint

# 1. Leakage-free group-stratified split (template_id / assignment_id)
make split MANIFEST=data/raw/manifest.jsonl

# 2. Teacher distillation (30B) + rejection sampling
export TEACHER_BASE_URL="http://localhost:8000/v1" TEACHER_API_KEY="YOUR_KEY"
make distill && make filter
make distill-code && make filter-code

# 3. QLoRA fine-tuning (or use the Colab notebook badge above)
pip install -e ".[train]"
make train-4b

# 4. Merge LoRA + export GGUF Q4_K_M + mmproj F16 (keep >= Q8_0)
python scripts/export.py --base Qwen/Qwen3-VL-4B-Instruct --adapter outputs/qwen3vl_4b_siamdoc \
  --merged-out merged/qwen3vl_4b --gguf-out outputs/gguf --llama-cpp-dir /path/to/llama.cpp

# 5. Evaluate on RTX 5060 (8 GB VRAM) & push to Hugging Face Hub
make eval RUN_NAME=qwen3vl_4b
make eval-code RUN_NAME=qwen3vl_4b
python scripts/push_hub.py --folder outputs/gguf --repo-id chisanucha-plum/siamdoc-qwen3vl-4b-gguf --artifact-type gguf --dry-run
```

## Benchmark Results (Template)

| Model | Params / Quant | Mode | Micro-F1 (%) ↑ | Line-Item F1 (%) ↑ | Strict JSON (%) ↑ | Median TTFT (ms) ↓ | Peak VRAM (GB) ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Muse Glimmer 1.5** *(Teacher)* | 30B (API / BF16) | CoT + JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(Zero-shot)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(SiamDoc)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(SiamDoc)* | 4B / Q4_K_M | CoT + JSON | — | — | — | — | — |
| **Qwen3-VL-8B** *(SiamDoc)* | 8B / Q4_K_M | Direct JSON | — | — | — | — | — |

## References

- [llama.cpp](https://github.com/ggml-org/llama.cpp) — 2-pass VLM GGUF conversion (`--mmproj`), `llama-quantize`, `llama-server`
- [Hugging Face Model Cards](https://huggingface.co/docs/hub/model-cards) & [Upload Guide](https://huggingface.co/docs/huggingface_hub/guides/upload)
- [PyThaiNLP](https://pythainlp.org/) — `pythainlp.util.normalize`
- [SciPy](https://docs.scipy.org/) — `scipy.optimize.linear_sum_assignment`

## Privacy & License

Raw documents and student submissions are gitignored (`data/raw/*`, `data/splits/*`, `data/distilled/*.jsonl`). Hash student IDs with `siamdoc.io.anonymize_student_id()`. Code license: **Apache-2.0** ([LICENSE](LICENSE)).
