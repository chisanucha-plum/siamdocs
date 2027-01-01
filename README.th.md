<p align="center">
  <img src="assets/logo.svg" width="88" alt="SiamDoc logo" />
</p>

<h1 align="center">SiamDoc</h1>

<p align="center">
  โมเดลอ่านลายมือภาษาไทยที่ fine-tune และบีบอัดจาก <code>ATH-MaaS/OvisOCR3</code> (0.85B เหลือ ~0.40B, Apache-2.0)
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-132A46" alt="Apache-2.0 license" /></a>
  <img src="https://img.shields.io/badge/base-OvisOCR3%20(0.85B)-2A7F8E" alt="Base model OvisOCR3" />
  <img src="https://img.shields.io/badge/dataset-iApp%20Thai%20Handwriting-475569" alt="Dataset iApp Thai Handwriting" />
</p>

<p align="center">
  <a href="README.md">English</a> · <b>ภาษาไทย</b>
</p>

SiamDoc นำ [`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3) มาเทรนลายมือภาษาไทยบน NVIDIA L4 ใบเดียว ด้วยชุดข้อมูล [`iapp/thai_handwriting_dataset`](https://huggingface.co/datasets/iapp/thai_handwriting_dataset) (13,550 บรรทัด แบ่ง 90/10 โดยไม่ให้ประโยคซ้ำข้าม split, Apache-2.0) เป้าหมายคือโมเดลขนาดประมาณ 0.40B ที่รันออฟไลน์บนการ์ดจอทั่วไปอย่าง RTX 5060 (8 GB VRAM) ส่วนโค้ดรุ่นแรกสำหรับสกัดใบกำกับภาษี (`Qwen3-VL-4B` QLoRA บน Netra) เก็บไว้ที่ git tag [`v1-netra-invoice`](https://github.com/chisanucha-plum/siamdocs/releases/tag/v1-netra-invoice)

## แผนภาพ

![แผนภาพการเตรียมข้อมูลและแบ่ง split](docs/fig1_data_pipeline.svg)

![แผนภาพขั้นตอนการเทรนและบีบอัดโมเดล](docs/fig2_training_pipeline.svg)

![สัดส่วนพารามิเตอร์แต่ละส่วน](docs/fig3_model_architecture.svg)

## โครงสร้างพารามิเตอร์

`ATH-MaaS/OvisOCR3` มีพารามิเตอร์จริง 852.99M ตัว โดย tied token embeddings (`vocab_size=248,320`, `hidden_size=1,024`) กินพื้นที่เกือบหนึ่งในสามของทั้งโมเดล ดังนั้นหากตัดแค่ชั้น LM จะยังไม่ลงถึง 0.40B ต้องตัดคำศัพท์ที่ไม่ได้ใช้ร่วมด้วย

| ส่วนประกอบ | พารามิเตอร์ (M) | สัดส่วน |
| :--- | :---: | :---: |
| Vision encoder (ViT, 12 layers) | 100.59 | 11.8% |
| Tied embeddings (248,320 x 1,024) | 254.28 | 29.8% |
| LM full attention (6 layers) | 110.12 | 12.9% |
| LM linear attention (18 layers) | 388.00 | 45.5% |
| รวม (24 LM layers) | 852.99 | 100.0% |

เมื่อตัด LM เหลือ 12 layers (3 บล็อกแบบ `[linear, linear, linear, full]`) ขนาดจะอยู่ที่ 603.93M ถ้าตัด vocab เหลือเฉพาะไทยและอังกฤษราว 48K tokens จะลงเหลือประมาณ 398.80M โดยยังเก็บ ViT 100.59M ไว้ครบ

## ผลทดสอบ

วัดบนภาพ validation 100 บรรทัดจาก `iapp/thai_handwriting_dataset` (ขยายด้านยาวให้ได้อย่างน้อย 1,600 px บน NVIDIA L4 22 GB) ค่า CER และ latency ยิ่งต่ำยิ่งดี ส่วน exact match ยิ่งสูงยิ่งดี

| รอบรัน | ขนาด | Exact match (%) | Mean CER (%) | Median CER (%) | Median latency (ms) | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | 853M | 0.00 | 96.75 | 51.61 | 1,069.1 | 2.328 |
| `ovisocr3_th_085b` (Phase 2A, 1 epoch) | 853M | 43.00 | 7.50 | 1.87 | 855.6 | 5.110* |
| `ovisocr3_th_085b_v2` (Phase 2A-v2) | 853M | รอผล | รอผล | รอผล | รอผล | รอผล |
| `ovisocr3_th_12l_060b` (Phase 2B) | 604M | รอผล | รอผล | รอผล | รอผล | รอผล |
| `ovisocr3_th_12l_040b` (Phase 2C) | ~399M | รอผล | รอผล | รอผล | รอผล | รอผล |

*ค่า VRAM ของ `ovisocr3_th_085b` วัดต่อทันทีหลังเทรนใน session เดียวกัน หากโหลดมา inference อย่างเดียวจะใช้ประมาณ 2.33 GB

การเทรน `bf16` แบบเต็ม 1 epoch ใช้เวลา 132.6 นาทีบน L4 และลดจำนวนใบที่หลุดลูป (CER > 50%) จาก 51/100 เหลือ 4/100 เมื่อแยกตามแหล่งข้อมูล พบว่าชุด `Wang` (n=80 ประโยคทั่วไป) ได้ Mean CER 4.12% และ Median CER 1.79% ขณะที่ความผิดส่วนใหญ่กระจุกในชุด `BEST 2019` (n=20 คำสั้นตัวหวัด: Mean CER 20.99%, Median CER 7.47%) จึงเพิ่มน้ำหนัก `BEST 2019` เป็น 2 เท่าใน Phase 2A-v2 ก่อนนำไปตัดชั้นโมเดล การวัดผลจริงขั้นสุดท้ายจะใช้ชุดภาพลายมือใบงานนักเรียนไทยที่ไม่เคยนำมาเทรนและตัดข้อมูลระบุตัวตนออกแล้ว

## Notebooks

| ไฟล์ | หน้าที่ | Colab |
| :--- | :--- | :---: |
| [`phase1_ovis_handwriting_baseline.ipynb`](notebooks/phase1_ovis_handwriting_baseline.ipynb) | นับพารามิเตอร์ แบ่ง split 90/10 และวัด baseline CER | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase1_ovis_handwriting_baseline.ipynb) |
| [`phase2a_train_ovisocr3_th.ipynb`](notebooks/phase2a_train_ovisocr3_th.ipynb) | Full `bf16` SFT ของ `OvisOCR3` (0.85B, 1 epoch) | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2a_train_ovisocr3_th.ipynb) |
| [`phase2a_v2_polish_ovisocr3_th.ipynb`](notebooks/phase2a_v2_polish_ovisocr3_th.ipynb) | เทรนต่อจาก 2A โดยเพิ่ม `BEST 2019` 2 เท่า | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2a_v2_polish_ovisocr3_th.ipynb) |
| [`phase2b_prune_layers_060b.ipynb`](notebooks/phase2b_prune_layers_060b.ipynb) | ตัด LM จาก 24 เหลือ 12 layers และทำ recovery SFT | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2b_prune_layers_060b.ipynb) |

## การใช้งาน

```bash
pip install -e ".[dev]"
make test && make lint

# ตรวจสอบไฟล์โมเดลก่อนอัปโหลดขึ้น Hugging Face Hub
python scripts/push_hub.py --folder outputs/ovisocr3_th_085b \
  --repo-id chisanucha-plum/siamdoc-ovisocr3-th --artifact-type merged --dry-run
```

## โครงสร้างไฟล์

```text
assets/logo.svg      โลโก้โปรเจกต์
docs/                แผนภาพงานวิจัย (SVG)
notebooks/           Colab notebooks สำหรับ audit เทรน และตัดชั้นโมเดล
src/siamdoc/io.py    ฟังก์ชันอ่านเขียน JSONL และแฮชรหัสนักเรียน
scripts/push_hub.py  ตรวจไฟล์และอัปโหลดขึ้น Hugging Face Hub
hub/MODEL_CARD.md    เทมเพลต Model Card
report/              รายงาน LaTeX
tests/               ชุดทดสอบการตรวจไฟล์ release
```

## ความเป็นส่วนตัวและสัญญาอนุญาต

ห้าม commit หรือเผยแพร่รูปใบงานนักเรียนดิบ `.gitignore` ปิดกั้น `data/raw/*`, `data/splits/*` และ `data/distilled/*` ไว้แล้ว ให้ครอปชื่อ รหัสนักเรียน และลายเซ็นออกตั้งแต่ในเครื่อง และแฮชรหัสด้วย `siamdoc.io.anonymize_student_id()`

โค้ดใน repo นี้, `ATH-MaaS/OvisOCR3` และ `iapp/thai_handwriting_dataset` ใช้สัญญาอนุญาต Apache-2.0 ดูรายละเอียดใน [LICENSE](LICENSE)
