<p align="center">
  <img src="assets/logo.svg" width="88" alt="SiamDoc logo" />
</p>

<h1 align="center">SiamDoc</h1>

<p align="center">
  Thai handwriting recognition fine-tuned and pruned from <code>ATH-MaaS/OvisOCR3</code> (0.85B to ~0.40B, Apache-2.0).
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-132A46" alt="Apache-2.0 license" /></a>
  <img src="https://img.shields.io/badge/base-OvisOCR3%20(0.85B)-2A7F8E" alt="Base model OvisOCR3" />
  <img src="https://img.shields.io/badge/dataset-iApp%20Thai%20Handwriting-475569" alt="Dataset iApp Thai Handwriting" />
</p>

<p align="center">
  <b>English</b> · <a href="README.th.md">ภาษาไทย</a>
</p>

SiamDoc adapts [`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3) to Thai handwriting on a single NVIDIA L4 GPU using [`iapp/thai_handwriting_dataset`](https://huggingface.co/datasets/iapp/thai_handwriting_dataset) (13,550 lines, text-grouped 90/10 split, Apache-2.0). The target is a compact ~0.40B model for offline inference on consumer GPUs such as an RTX 5060 (8 GB VRAM). Earlier invoice extraction code (`Qwen3-VL-4B` QLoRA on Netra) is kept at git tag [`v1-netra-invoice`](https://github.com/chisanucha-plum/siamdocs/releases/tag/v1-netra-invoice).

## Figures

![Data preparation and split pipeline](docs/fig1_data_pipeline.svg)

![Phased training and compression workflow](docs/fig2_training_pipeline.svg)

![Parameter budget breakdown](docs/fig3_model_architecture.svg)

## Parameter audit

`ATH-MaaS/OvisOCR3` has 852.99M unique parameters. Tied token embeddings (`vocab_size=248,320`, `hidden_size=1,024`) account for nearly a third of the model, so depth pruning alone does not reach 0.40B without trimming unused tokens.

| Component | Parameters (M) | Share |
| :--- | :---: | :---: |
| Vision encoder (ViT, 12 layers) | 100.59 | 11.8% |
| Tied embeddings (248,320 x 1,024) | 254.28 | 29.8% |
| Language model full attention (6 layers) | 110.12 | 12.9% |
| Language model linear attention (18 layers) | 388.00 | 45.5% |
| Total (24 LM layers) | 852.99 | 100.0% |

Keeping 16 LM layers (four `[linear, linear, linear, full]` blocks) with the trimmed 45,299-token Thai and English vocabulary yields 479.05M parameters; keeping 12 LM layers leaves about 396M parameters (~0.40B) while keeping the 100.59M ViT intact.

## Results

### `iApp` validation (`n=100`: 20 `BEST 2019` + 80 `Wang`)

Longest side resized up to at least 1,600 px on an NVIDIA L4 (22 GB). Lower CER and latency are better; higher exact match is better.

| Run | Params | LM / Vocab | Exact match (%) | Mean CER (%) | Median CER (%) | Micro-CER (%) | Latency (ms) | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | 852.99M | 24L / 248K | 0.00 | 96.75 | 51.61 | 87.06 | 1,069.1 | 2.328 |
| `ovisocr3_th_085b` (Phase 2A) | 852.99M | 24L / 248K | 43.00 | 7.50 | 1.87 | 5.90 | 855.6 | 5.110* |
| `ovisocr3_th_085b_v2` (Phase 2A-v2) | 852.99M | 24L / 248K | 43.00 | 9.41 | 2.80 | 7.88 | 850.5 | 2.551 |
| `ovisocr3_th_vocab45k` (Phase 2C, 0-step trim) | 645.09M | 24L / 45K | 44.00 | 8.07 | 2.46 | 6.84 | 794.8 | 3.156 |
| `ovisocr3_th_16l_vocab45k` (Phase 2B) | 479.05M | 16L / 45K | 39.00 | 7.52 | 2.13 | 5.67 | 554.5 | 1.260 |
| `ovisocr3_th_12l_vocab45k` (planned) | ~396M | 12L / 45K | pending | pending | pending | pending | pending | pending |

*`ovisocr3_th_085b` VRAM was recorded right after training in the same Colab session. Standalone inference uses about 2.33 GB.

Per-source `iApp` mean CER (`BEST 2019` / `Wang`): Phase 2A `20.99%` / `4.12%`, Phase 2A-v2 `23.03%` / `6.01%`, Phase 2C `17.27%` / `5.77%`, Phase 2B `19.12%` / `4.62%`. Severe errors (CER > 50%) dropped from 51/100 (`base`) to 4/100 (`2A` and `2C`) and 2/100 (`2B`). Unexpected CJK leaks dropped from 1 (`2A-v2`) to 0 (`2C` and `2B`).

### Unseen `ThaiOCRBench` handwritten (`n=209`, CC BY-SA 4.0)

`bypkt/thai_handwritten_datasets` was excluded after deduplication showed 10,000/10,000 text overlap with `iApp`.

| Run | Params | Exact match (%) | Capped CER (%) | Median CER (%) | Micro-CER (%) | CJK leaks | Latency (ms) | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | 852.99M | 0.48 | 84.09 | 91.30 | 127.88 | 4 | 1,200.5 | 5.152 |
| `ovisocr3_th_085b` (2A) | 852.99M | 1.44 | 65.42 | 78.48 | 111.36 | 0 | 694.6 | 3.560 |
| `ovisocr3_th_085b_v2` (2A-v2) | 852.99M | 2.87 | 62.06 | 71.43 | 106.31 | 1 | 690.2 | 3.560 |
| `ovisocr3_th_vocab45k` (2C, 0-step trim) | 645.09M | 2.87 | 62.41 | 75.00 | 126.95 | 0 | 701.2 | 3.154 |
| `ovisocr3_th_16l_vocab45k` (2B) | 479.05M | 0.00 | 84.34 | 90.62 | 210.63 | 0 | 444.4 | 1.258 |

Capped CER clamps per-sample error at 100% so a single looping output does not dominate the mean. Raw uncapped means on this split exceed 195% due to repetition loops on multi-line pages and short numeric items.

### Small Hugging Face models (`iApp` val subset, `n=58`: 20 `BEST 2019` + 38 `Wang`)

| Model | Device | Exact match (%) | Mean CER (%) | Median CER (%) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_th_085b` (2A, 853M) | L4 GPU | 44.83 | 10.22 | 1.87 | 830.1 |
| `ovisocr3_th_085b_v2` (2A-v2, 853M) | L4 GPU | 43.10 | 11.36 | 3.17 | 801.1 |
| `openthaigpt/thai-trocr` ONNX (103M, greedy) | CPU | 1.72 | 79.92 | 85.98 | 1,072.2 |
| `iapp/OpenThai2.2-OCR-Text` `rec.onnx` (~0.6M) | CPU | 0.00 | 81.60 | 93.75 | 11.5 |
| `imsobluu/thai-line-ocr` `w<=320` (2.2 MB) | CPU | 0.00 | 85.78 | 91.68 | 50.5 |
| `imsobluu/thai-line-ocr` dynamic (2.2 MB) | CPU | 0.00 | 86.91 | 94.12 | 51.9 |

`thai-trocr` used greedy decoding from `satjawat/thai-trocr-onnx` (resizing wide lines to 384x384) rather than beam search (`num_beams=4`). `OpenThai2.2` and `imsobluu` target printed text rather than handwriting.

### Key findings and next steps

- Zero-shot BPE-closed vocabulary trimming (`248,320` to `45,299` tokens, 0 retraining steps) saved 207.89M parameters (-24.37%), removed all unexpected CJK leaks on both benchmarks, cut `iApp` val latency from 850.5 ms to 794.8 ms, and improved `iApp` val CER from 9.41% to 8.07% (`BEST 2019` 23.03% to 17.27%).
- Full-page worksheet demo using 4.2 MB of Apache-2.0 ONNX helpers (`det.onnx` 1.78 MB and `rec.onnx` 2.39 MB from `iapp/OpenThai2.2-OCR-Text-20261127`, routing boxes with confidence >= 0.88 as printed text): across 38 kept lines (12 printed, 26 handwritten) on an anonymized Thai student worksheet, `L24` (645M) took 10.08 s (2.46 GB VRAM, 8 exact handwritten sentences) vs 7.63 s (2.15 GB VRAM, 6 exact handwritten sentences) for `L16` (479M).
- `ovisocr3_th_vocab45k` (645M) is currently the best general checkpoint. `ovisocr3_th_16l_vocab45k` (479M, 73.5 min recovery SFT, kept blocks `[0, 1, 3, 5]`) matches 2A on `iApp` val (7.52% mean, 5.67% micro-CER, 1.26 GB VRAM) but overfits to `iApp` wording and province names on `ThaiOCRBench` and stray worksheet crops.
- Next steps: train mixed-domain recovery SFT on `L16` (single-line `iApp` 1x, synthetic multi-line pages from `iApp` train, synthetic printed Thai/digits/English, varied prompts) with logit KD from `L24`, then test `12L` (~396M) and measure RTX 5060 (8 GB) latency.

## Notebooks

| Notebook | Purpose | Colab |
| :--- | :--- | :---: |
| [`phase1_ovis_handwriting_baseline.ipynb`](notebooks/phase1_ovis_handwriting_baseline.ipynb) | Parameter audit, text-grouped 90/10 split, baseline CER | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase1_ovis_handwriting_baseline.ipynb) |
| [`phase2a_train_ovisocr3_th.ipynb`](notebooks/phase2a_train_ovisocr3_th.ipynb) | Full `bf16` SFT of `OvisOCR3` (0.85B, 1 epoch) | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2a_train_ovisocr3_th.ipynb) |
| [`phase2a_v2_polish_ovisocr3_th.ipynb`](notebooks/phase2a_v2_polish_ovisocr3_th.ipynb) | Continuation run with 2x `BEST 2019` oversampling | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2a_v2_polish_ovisocr3_th.ipynb) |
| [`phase2c_trim_vocab.ipynb`](notebooks/phase2c_trim_vocab.ipynb) | Safe BPE-closed Thai and English vocab trimming (248K to 45K, 645M) | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2c_trim_vocab.ipynb) |
| [`phase2b_prune_layers_060b.ipynb`](notebooks/phase2b_prune_layers_060b.ipynb) | Block-wise depth pruning from 645M to 16L (479M) or 12L (~396M) | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2b_prune_layers_060b.ipynb) |
| [`phase3_eval_unseen.ipynb`](notebooks/phase3_eval_unseen.ipynb) | Unseen handwriting evaluation on `ThaiOCRBench` (209 samples) | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase3_eval_unseen.ipynb) |

## Usage

```bash
pip install -e ".[dev]"
make test && make lint

# Validate a model directory before uploading to Hugging Face Hub
python scripts/push_hub.py --folder outputs/ovisocr3_th_085b \
  --repo-id chisanucha-plum/siamdoc-ovisocr3-th --artifact-type merged --dry-run
```

## Layout

```text
assets/logo.svg      Project mark
docs/                Research figures (SVG)
notebooks/           Colab notebooks for audit, training, and pruning
src/siamdoc/io.py    JSONL helpers and student ID hashing
scripts/push_hub.py  Artifact check and Hugging Face upload CLI
hub/MODEL_CARD.md    Model card template
report/              LaTeX technical report
tests/               Release validation tests
```

## Privacy and license

Do not commit or publish raw student work. `.gitignore` excludes `data/raw/*`, `data/splits/*`, and `data/distilled/*`. Crop names, student IDs, and signatures locally, and hash identifiers with `siamdoc.io.anonymize_student_id()`.

Code in this repository, `ATH-MaaS/OvisOCR3`, and `iapp/thai_handwriting_dataset` are licensed under Apache-2.0. See [LICENSE](LICENSE).
