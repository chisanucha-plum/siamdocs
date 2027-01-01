<p align="center">
  <img src="assets/logo.svg" width="96" alt="SiamDoc Logo" />
</p>

<h1 align="center">SiamDoc</h1>

<p align="center">
  <b>โมเดลอ่านลายมือภาษาไทยขนาดเล็ก (`0.85B → ~0.40B`, Apache-2.0)</b><br/>
  Fine-tune และบีบอัดจาก <code>ATH-MaaS/OvisOCR3</code> สำหรับใบงานนักเรียนไทยจริงบน GPU ทั่วไป
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0F3D3E" alt="License" /></a>
  <img src="https://img.shields.io/badge/base-OvisOCR3%20(0.85B)-14B8A6" alt="Base Model" />
  <img src="https://img.shields.io/badge/data-iApp%20Thai%20Handwriting-F59E0B" alt="Dataset" />
  <a href="https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2a_v2_polish_ovisocr3_th.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab" /></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>ภาษาไทย</b>
</p>

---

## เป้าหมาย

สร้างโมเดลอ่านลายมือภาษาไทยที่เล็ก เร็ว และใช้เชิงพาณิชย์ได้ (**Apache-2.0**) โดยเทรนบน **Colab L4** ใบเดียว และรันใช้งานจริงบน **RTX 5060 (8 GB VRAM)**:

1. **สอนภาษาไทย:** Fine-tune [`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3) (`0.85B`) ด้วย [`iapp/thai_handwriting_dataset`](https://huggingface.co/datasets/iapp/thai_handwriting_dataset) (`13,550` บรรทัด, แบ่ง `90/10` แบบกันข้อความซ้ำ, **Apache-2.0**)
2. **บีบอัดขนาด:** ตัด LM blocks (`24 → 12` layers = `603.9M`) และตัด vocab (`248,320 → ~48K` = `~398.8M`) โดยคง Vision Encoder (`100.6M`) ไว้ครบ
3. **วัดผลจริง:** ประเมินบน **ภาพถ่ายใบงานนักเรียนไทยที่ครอปข้อมูลระบุตัวตนออกทั้งหมด** *(PDPA-safe, ไม่เผยแพร่ภาพดิบ)*

> โค้ด `v1` งานสกัดใบกำกับภาษี (`Qwen3-VL-4B` QLoRA บน Netra) เก็บไว้ที่ git tag [`v1-netra-invoice`](https://github.com/chisanucha-plum/siamdocs/releases/tag/v1-netra-invoice)

## โครงสร้างพารามิเตอร์ (`OvisOCR3`)

| ส่วนประกอบ | Params (M) | สัดส่วน |
| :--- | :---: | :---: |
| Vision Encoder (`ViT`, 12 layers) | `100.59` | `11.8%` |
| Tied Token Embeddings (`248,320 × 1,024`) | `254.28` | `29.8%` |
| LM Full Attention (`6` layers) | `110.12` | `12.9%` |
| LM Linear Attention (`18` layers) | `388.00` | `45.5%` |
| **รวม (`24` LM layers)** | **`852.99`** | **`100%`** |

## ผลทดสอบ (`iApp val`, 100 บรรทัด, ด้านยาว ≥ 1,600 px)

| โมเดล | ขนาด | Exact Match ↑ | Mean CER (%) ↓ | Median CER (%) ↓ | Median Latency (ms) ↓ | Peak VRAM (GB) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | `0.85B` | `0.00%` | `96.75` | `51.61` | `1,069.1` | `2.328` |
| **`ovisocr3_th_085b`** *(Phase 2A, 1 ep)* | `0.85B` | **`43.00%`** | **`7.50`** | **`1.87`** | **`855.6`** | `5.110`\* |
| `ovisocr3_th_085b_v2` *(Phase 2A-v2)* | `0.85B` | — | — | — | — | — |
| `ovisocr3_th_12l_060b` *(Phase 2B)* | `0.60B` | — | — | — | — | — |
| `ovisocr3_th_12l_040b` *(Phase 2C)* | `0.40B` | — | — | — | — | — |

*\*วัดต่อทันทีหลังเทรนใน session เดียวกัน ตอนโหลด inference เดี่ยว ๆ ใช้ `~2.33 GB`*

**แยกตามแหล่งข้อมูล (Phase 2A):** `Wang` (`n=80`) ได้ **`4.12%` Mean / `1.79%` Median CER** ส่วน `BEST 2019` (`n=20`) ยังอยู่ที่ **`20.99%` Mean / `7.47%` Median CER** จึงเพิ่ม `BEST 2019 × 2` ใน Phase 2A-v2 — ใบที่หลุดลูป (`CER > 50%`) ลดจาก `51/100` เหลือ `4/100`

## วิธีใช้งานเบื้องต้น

```bash
pip install -e ".[dev]"
make test && make lint

# ตรวจสอบก่อนอัปโหลดขึ้น Hugging Face Hub
python scripts/push_hub.py --folder outputs/ovisocr3_th_085b \
  --repo-id chisanucha-plum/siamdoc-ovisocr3-th --artifact-type merged --dry-run
```

## โครงสร้างโปรเจกต์

```text
├── assets/logo.svg        # โลโก้ SVG
├── notebooks/             # Colab notebooks: phase1, phase2a, phase2a_v2, phase2b
├── src/siamdoc/io.py      # I/O helpers และแฮชรหัสนักเรียน (PDPA)
├── scripts/push_hub.py    # ตรวจสอบและอัปโหลดขึ้น Hugging Face Hub
├── hub/MODEL_CARD.md      # เทมเพลต Model Card
├── report/                # รายงาน LaTeX (3–5 หน้า)
└── tests/                 # ชุดทดสอบ pytest
```

## ความเป็นส่วนตัว (PDPA) และสัญญาอนุญาต

- ห้าม commit หรือเผยแพร่รูปใบงานนักเรียนดิบ (`.gitignore` กัน `data/raw/*`, `data/splits/*`, `data/distilled/*` แล้ว) — ครอปชื่อ/รหัส/ลายเซ็นทิ้งตั้งแต่ในเครื่อง และใช้ `siamdoc.io.anonymize_student_id()`
- โค้ด, base model (`ATH-MaaS/OvisOCR3`), และชุดข้อมูล (`iapp/thai_handwriting_dataset`) ใช้สัญญาอนุญาต **Apache-2.0** ([LICENSE](LICENSE))
