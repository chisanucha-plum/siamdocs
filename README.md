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

Keeping 12 LM layers (three `[linear, linear, linear, full]` blocks) leaves 603.93M parameters with the full vocabulary, or about 398.80M after trimming the vocabulary to ~48K Thai and English tokens while keeping the 100.59M ViT intact.

## Results

Evaluated on 100 held-out lines from `iapp/thai_handwriting_dataset` (longest side resized up to at least 1,600 px, NVIDIA L4 22 GB). Lower CER and latency are better; higher exact match is better.

| Run | Params | Exact match (%) | Mean CER (%) | Median CER (%) | Median latency (ms) | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | 853M | 0.00 | 96.75 | 51.61 | 1,069.1 | 2.328 |
| `ovisocr3_th_085b` (Phase 2A, 1 epoch) | 853M | 43.00 | 7.50 | 1.87 | 855.6 | 5.110* |
| `ovisocr3_th_085b_v2` (Phase 2A-v2) | 853M | pending | pending | pending | pending | pending |
| `ovisocr3_th_12l_060b` (Phase 2B) | 604M | pending | pending | pending | pending | pending |
| `ovisocr3_th_12l_040b` (Phase 2C) | ~399M | pending | pending | pending | pending | pending |

*`ovisocr3_th_085b` VRAM was recorded right after training in the same Colab session. Standalone inference uses about 2.33 GB.

One epoch of full `bf16` fine-tuning cut severe repetition loops (CER > 50%) from 51/100 to 4/100 and took 132.6 minutes on an L4. On the `Wang` subset (n=80 natural sentences), Phase 2A reached 4.12% mean CER and 1.79% median CER. Most remaining errors came from short cursive `BEST 2019` lines (n=20: 20.99% mean CER, 7.47% median CER), so Phase 2A-v2 oversamples `BEST 2019` 2x before pruning. A separate unseen test set of anonymized Thai school handwriting photos is planned for final evaluation.

## Notebooks

| Notebook | Purpose | Colab |
| :--- | :--- | :---: |
| [`phase1_ovis_handwriting_baseline.ipynb`](notebooks/phase1_ovis_handwriting_baseline.ipynb) | Parameter audit, text-grouped 90/10 split, baseline CER | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase1_ovis_handwriting_baseline.ipynb) |
| [`phase2a_train_ovisocr3_th.ipynb`](notebooks/phase2a_train_ovisocr3_th.ipynb) | Full `bf16` SFT of `OvisOCR3` (0.85B, 1 epoch) | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2a_train_ovisocr3_th.ipynb) |
| [`phase2a_v2_polish_ovisocr3_th.ipynb`](notebooks/phase2a_v2_polish_ovisocr3_th.ipynb) | Continuation run with 2x `BEST 2019` oversampling | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2a_v2_polish_ovisocr3_th.ipynb) |
| [`phase2b_prune_layers_060b.ipynb`](notebooks/phase2b_prune_layers_060b.ipynb) | Block-wise depth pruning (24 to 12 LM layers) and recovery SFT | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2b_prune_layers_060b.ipynb) |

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
