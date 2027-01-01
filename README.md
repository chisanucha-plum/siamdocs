<p align="center">
  <img src="assets/logo.svg" width="96" alt="SiamDoc Logo" />
</p>

<h1 align="center">SiamDoc</h1>

<p align="center">
  <b>Compact Thai handwriting recognition (`0.85B → ~0.40B`, Apache-2.0).</b><br/>
  Fine-tuned &amp; pruned from <code>ATH-MaaS/OvisOCR3</code> for real-world Thai student handwriting on consumer GPUs.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0F3D3E" alt="License" /></a>
  <img src="https://img.shields.io/badge/base-OvisOCR3%20(0.85B)-14B8A6" alt="Base Model" />
  <img src="https://img.shields.io/badge/data-iApp%20Thai%20Handwriting-F59E0B" alt="Dataset" />
  <a href="https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2a_v2_polish_ovisocr3_th.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab" /></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.th.md">ภาษาไทย</a>
</p>

---

## Goal

Build a small, commercial-friendly (**Apache-2.0**) Thai handwriting OCR model trained on a single **Colab L4** and fast on **RTX 5060 (8 GB VRAM)**:

1. **Adapt** [`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3) (`0.85B`) to Thai handwriting using [`iapp/thai_handwriting_dataset`](https://huggingface.co/datasets/iapp/thai_handwriting_dataset) (`13,550` lines, text-grouped `90/10` split, **Apache-2.0**).
2. **Compress** via block-wise depth pruning (`24 → 12` LM layers = `603.9M`) and safe vocabulary trimming (`248,320 → ~48K` = `~398.8M`, keeping the full `100.6M` ViT).
3. **Evaluate** honestly on **held-out, anonymized Thai student handwriting photos** *(PDPA-compliant, never published raw)*.

> Previous `v1` Thai invoice extraction code (`Qwen3-VL-4B` QLoRA on Netra) is preserved at git tag [`v1-netra-invoice`](https://github.com/chisanucha-plum/siamdocs/releases/tag/v1-netra-invoice).

## Model Parameter Audit (`OvisOCR3`)

| Component | Params (M) | Share |
| :--- | :---: | :---: |
| Vision Encoder (`ViT`, 12 layers) | `100.59` | `11.8%` |
| Tied Token Embeddings (`248,320 × 1,024`) | `254.28` | `29.8%` |
| LM Full Attention (`6` layers) | `110.12` | `12.9%` |
| LM Linear Attention (`18` layers) | `388.00` | `45.5%` |
| **Total (`24` LM layers)** | **`852.99`** | **`100%`** |

Pruning `24 → 12` LM layers (`[L, L, L, F]` blocks) brings the model to **`603.93M`**; combining with a trimmed ~48K Thai+EN vocabulary targets **`~398.80M` (`0.40B`)**.

## Benchmark Results (`iApp val`, 100 lines, long side ≥ 1,600 px)

| Model | Params | Exact Match ↑ | Mean CER (%) ↓ | Median CER (%) ↓ | Median Latency (ms) ↓ | Peak VRAM (GB) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | `0.85B` | `0.00%` | `96.75` | `51.61` | `1,069.1` | `2.328` |
| **`ovisocr3_th_085b`** *(Phase 2A, 1 ep)* | `0.85B` | **`43.00%`** | **`7.50`** | **`1.87`** | **`855.6`** | `5.110`\* |
| `ovisocr3_th_085b_v2` *(Phase 2A-v2)* | `0.85B` | — | — | — | — | — |
| `ovisocr3_th_12l_060b` *(Phase 2B)* | `0.60B` | — | — | — | — | — |
| `ovisocr3_th_12l_040b` *(Phase 2C)* | `0.40B` | — | — | — | — | — |

*\*Measured immediately after training in the same session; fresh-load inference uses `~2.33 GB`.*

**Phase 2A breakdown:** `Wang` (`n=80`) reached **`4.12%` Mean / `1.79%` Median CER**, while `BEST 2019` (`n=20`) remained **`20.99%` Mean / `7.47%` Median CER** — driving the `2×` `BEST 2019` oversampling in Phase 2A-v2. Severe loops (`CER > 50%`) dropped from `51/100` to `4/100`.

## Quickstart

```bash
pip install -e ".[dev]"
make test && make lint

# Validate & upload a model folder to Hugging Face Hub
python scripts/push_hub.py --folder outputs/ovisocr3_th_085b \
  --repo-id chisanucha-plum/siamdoc-ovisocr3-th --artifact-type merged --dry-run
```

## Project Layout

```text
├── assets/logo.svg        # Vector brand mark
├── notebooks/             # Colab notebooks: phase1, phase2a, phase2a_v2, phase2b
├── src/siamdoc/io.py      # JSONL helpers & PDPA student ID hashing
├── scripts/push_hub.py    # Release validation & Hugging Face upload CLI
├── hub/MODEL_CARD.md      # Hugging Face Model Card template
├── report/                # LaTeX technical report (3–5 pages)
└── tests/                 # Release validation tests (pytest)
```

## Privacy & License

- Raw student work is never committed or published (`.gitignore` excludes `data/raw/*`, `data/splits/*`, `data/distilled/*`). Crop out names, IDs, and signatures locally and hash IDs via `siamdoc.io.anonymize_student_id()`.
- Code, base model (`ATH-MaaS/OvisOCR3`), and training dataset (`iapp/thai_handwriting_dataset`) are **Apache-2.0** ([LICENSE](LICENSE)).
