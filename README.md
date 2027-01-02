<p align="center">
  <img src="assets/logo.svg" width="84" alt="SiamDoc logo" />
</p>

<h1 align="center">SiamDoc</h1>

<p align="center">
  Compact Thai handwriting OCR compressed from <code>ATH-MaaS/OvisOCR3</code> (0.85B to 0.48B, Apache-2.0).
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-132A46" alt="Apache-2.0 license" /></a>
  <img src="https://img.shields.io/badge/base-OvisOCR3%200.85B-2A7F8E" alt="Base model OvisOCR3" />
  <img src="https://img.shields.io/badge/models-0.65B%20%7C%200.48B-475569" alt="Compressed checkpoints 0.65B and 0.48B" />
</p>

<p align="center">
  <b>English</b> · <a href="README.th.md">ภาษาไทย</a>
</p>

SiamDoc adapts [`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3) (852.99M) to Thai handwriting on one NVIDIA L4 GPU using [`iapp/thai_handwriting_dataset`](https://huggingface.co/datasets/iapp/thai_handwriting_dataset) (12,194 training lines and 100 validation lines from a text-grouped 90/10 split). Compression combines BPE-closed Thai and English vocabulary pruning (248K to 45K tokens) with ShortGPT block-wise depth pruning (24 to 16 LM layers, keeping the 100.59M ViT intact). Earlier invoice extraction work is archived at tag [`v1-netra-invoice`](https://github.com/chisanucha-plum/siamdocs/releases/tag/v1-netra-invoice).

## Architecture and tradeoff

![SiamDoc hybrid Thai OCR architecture](docs/architecture.png)

![Thai handwriting accuracy vs speed scatter plot](docs/tradeoff-scatter.png)

*Scatter plot compares models on the same 58-line `iApp` validation subset (20 `BEST 2019` and 38 `Wang`). `thai-trocr` uses greedy ONNX (`satjawat/thai-trocr-onnx`). `OpenThai2.2 rec` targets printed text.*

## Results

### `iApp` validation (`n=100`, NVIDIA L4)

| Model | Params | LM / Vocab | Exact (%) | Mean CER (%) | Median (%) | Micro (%) | Latency (ms) | VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | 853M | 24L / 248K | 0.00 | 96.75 | 51.61 | 87.06 | 1,069.1 | 2.33 |
| `ovisocr3_th_085b` (2A) | 853M | 24L / 248K | 43.00 | 7.50 | 1.87 | 5.90 | 855.6 | 5.11* |
| `ovisocr3_th_085b_v2` (2A-v2) | 853M | 24L / 248K | 43.00 | 9.41 | 2.80 | 7.88 | 850.5 | 2.55 |
| `ovisocr3_th_vocab45k` (2C, 0-step) | 645M | 24L / 45K | 44.00 | 8.07 | 2.46 | 6.84 | 794.8 | 3.16 |
| `ovisocr3_th_16l_vocab45k` (2B) | 479M | 16L / 45K | 39.00 | 7.52 | 2.13 | 5.67 | 554.5 | 1.26 |

*Measured right after training. Standalone inference uses about 2.33 GB. `12L` (~396M) is planned next.

### Unseen `ThaiOCRBench` handwritten (`n=209`, CC BY-SA 4.0)

| Model | Params | Exact (%) | Capped CER (%) | Median (%) | CJK leaks | Latency (ms) | VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | 853M | 0.48 | 84.09 | 91.30 | 4 | 1,200.5 | 5.15 |
| `ovisocr3_th_085b` (2A) | 853M | 1.44 | 65.42 | 78.48 | 0 | 694.6 | 3.56 |
| `ovisocr3_th_085b_v2` (2A-v2) | 853M | 2.87 | 62.06 | 71.43 | 1 | 690.2 | 3.56 |
| `ovisocr3_th_vocab45k` (2C, 0-step) | 645M | 2.87 | 62.41 | 75.00 | 0 | 701.2 | 3.15 |
| `ovisocr3_th_16l_vocab45k` (2B) | 479M | 0.00 | 84.34 | 90.62 | 0 | 444.4 | 1.26 |

*Capped CER clamps per-sample error at 100% to prevent single looping pages from dominating the mean. `bypkt/thai_handwritten_datasets` was dropped after deduplication found 10,000/10,000 overlap with `iApp`.*

### Summary

- `ovisocr3_th_vocab45k` (0.65B) is the best general checkpoint. It removes 207.89M parameters (-24.4%) with zero retraining, drops CJK leaks to 0, improves `iApp` val CER from 9.41% to 8.07%, and keeps unseen `ThaiOCRBench` quality.
- `ovisocr3_th_16l_vocab45k` (0.48B, kept blocks `[0, 1, 3, 5]`) is the fastest compact checkpoint. It runs in 555 ms using 1.26 GB VRAM with 7.52% `iApp` val CER (5.67% micro-CER), but overfits to `iApp` vocabulary on `ThaiOCRBench`.
- Adding 4.2 MB of Apache-2.0 ONNX helpers (`det.onnx` and `rec.onnx` from `iapp/OpenThai2.2-OCR-Text-20261127`, confidence threshold 0.88) transcribed 38 mixed lines on an anonymized student worksheet in 10.08 s with `0.65B` (8 exact handwritten lines) and 7.63 s with `0.48B` (6 exact lines).
- Next work will run mixed-domain recovery SFT on `0.48B` with logit KD from `0.65B`, test `12L` (~396M) pruning, and benchmark on RTX 5060 (8 GB).

## Notebooks

| Notebook | Role | Colab |
| :--- | :--- | :---: |
| [`phase1_ovis_handwriting_baseline.ipynb`](notebooks/phase1_ovis_handwriting_baseline.ipynb) | Parameter audit, 90/10 split, baseline CER | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase1_ovis_handwriting_baseline.ipynb) |
| [`phase2a_train_ovisocr3_th.ipynb`](notebooks/phase2a_train_ovisocr3_th.ipynb) | Full `bf16` SFT (0.85B, 1 epoch) | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2a_train_ovisocr3_th.ipynb) |
| [`phase2a_v2_polish_ovisocr3_th.ipynb`](notebooks/phase2a_v2_polish_ovisocr3_th.ipynb) | Continuation SFT with 2x `BEST 2019` | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2a_v2_polish_ovisocr3_th.ipynb) |
| [`phase2c_trim_vocab.ipynb`](notebooks/phase2c_trim_vocab.ipynb) | BPE-closed Thai/EN vocab pruning (248K to 45K, 0.65B) | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2c_trim_vocab.ipynb) |
| [`phase2b_prune_layers_060b.ipynb`](notebooks/phase2b_prune_layers_060b.ipynb) | ShortGPT depth pruning (16L 0.48B / 12L ~0.40B) | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2b_prune_layers_060b.ipynb) |
| [`phase3_eval_unseen.ipynb`](notebooks/phase3_eval_unseen.ipynb) | Unseen `ThaiOCRBench` evaluation (209 samples) | [Open](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase3_eval_unseen.ipynb) |

## Usage and license

```bash
pip install -e ".[dev]"
make test && make lint
python scripts/push_hub.py --folder outputs/ovisocr3_th_vocab45k \
  --repo-id chisanucha-plum/siamdoc-ovisocr3-th --artifact-type merged --dry-run
```

Do not commit raw student work. Crop names and IDs locally, then hash identifiers with `siamdoc.io.anonymize_student_id()`. Code, `ATH-MaaS/OvisOCR3`, `iapp/thai_handwriting_dataset`, and the `OpenThai2.2` ONNX helpers use Apache-2.0. See [LICENSE](LICENSE).
