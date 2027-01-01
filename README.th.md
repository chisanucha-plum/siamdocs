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

เมื่อตัด vocab เหลือเฉพาะไทยและอังกฤษ 45,299 tokens (เก็บ ViT 100.59M ครบ) ขนาดรุ่น 24 layers จะลงเหลือ 645.09M ถ้าตัด LM เหลือ 16 layers จะได้ 479.05M และถ้าเหลือ 12 layers จะลงเหลือประมาณ 396M (~0.40B)

## ผลทดสอบ

### ชุด `iApp` validation (`n=100`: `BEST 2019` 20 ใบ + `Wang` 80 ใบ)

ขยายด้านยาวให้ได้อย่างน้อย 1,600 px บน NVIDIA L4 (22 GB) ค่า CER และ latency ยิ่งต่ำยิ่งดี ส่วน exact match ยิ่งสูงยิ่งดี

| รอบรัน | ขนาด | LM / Vocab | Exact match (%) | Mean CER (%) | Median CER (%) | Micro-CER (%) | Latency (ms) | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | 852.99M | 24L / 248K | 0.00 | 96.75 | 51.61 | 87.06 | 1,069.1 | 2.328 |
| `ovisocr3_th_085b` (Phase 2A) | 852.99M | 24L / 248K | 43.00 | 7.50 | 1.87 | 5.90 | 855.6 | 5.110* |
| `ovisocr3_th_085b_v2` (Phase 2A-v2) | 852.99M | 24L / 248K | 43.00 | 9.41 | 2.80 | 7.88 | 850.5 | 2.551 |
| `ovisocr3_th_vocab45k` (Phase 2C, 0-step trim) | 645.09M | 24L / 45K | 44.00 | 8.07 | 2.46 | 6.84 | 794.8 | 3.156 |
| `ovisocr3_th_16l_vocab45k` (Phase 2B) | 479.05M | 16L / 45K | 39.00 | 7.52 | 2.13 | 5.67 | 554.5 | 1.260 |
| `ovisocr3_th_12l_vocab45k` (แผนถัดไป) | ~396M | 12L / 45K | รอผล | รอผล | รอผล | รอผล | รอผล | รอผล |

*ค่า VRAM ของ `ovisocr3_th_085b` วัดต่อทันทีหลังเทรนใน session เดียวกัน หากโหลดมา inference อย่างเดียวจะใช้ประมาณ 2.33 GB

Mean CER แยกตามแหล่งข้อมูล (`BEST 2019` / `Wang`): Phase 2A `20.99%` / `4.12%`, Phase 2A-v2 `23.03%` / `6.01%`, Phase 2C `17.27%` / `5.77%`, Phase 2B `19.12%` / `4.62%` จำนวนใบที่หลุดหนัก (CER > 50%) ลดจาก 51/100 (`base`) เหลือ 4/100 (`2A` และ `2C`) และ 2/100 (`2B`) ส่วนอักษรจีนหลุด (CJK) ลดจาก 1 ใบ (`2A-v2`) เหลือ 0 (`2C` และ `2B`)

### ชุด unseen `ThaiOCRBench` handwritten (`n=209`, CC BY-SA 4.0)

ตัด `bypkt/thai_handwritten_datasets` ออกหลังตรวจพบว่าข้อความซ้ำกับ `iApp` ทั้งหมด 10,000/10,000 แถว

| รอบรัน | ขนาด | Exact match (%) | Capped CER (%) | Median CER (%) | Micro-CER (%) | CJK หลุด | Latency (ms) | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | 852.99M | 0.48 | 84.09 | 91.30 | 127.88 | 4 | 1,200.5 | 5.152 |
| `ovisocr3_th_085b` (2A) | 852.99M | 1.44 | 65.42 | 78.48 | 111.36 | 0 | 694.6 | 3.560 |
| `ovisocr3_th_085b_v2` (2A-v2) | 852.99M | 2.87 | 62.06 | 71.43 | 106.31 | 1 | 690.2 | 3.560 |
| `ovisocr3_th_vocab45k` (2C, 0-step trim) | 645.09M | 2.87 | 62.41 | 75.00 | 126.95 | 0 | 701.2 | 3.154 |
| `ovisocr3_th_16l_vocab45k` (2B) | 479.05M | 0.00 | 84.34 | 90.62 | 210.63 | 0 | 444.4 | 1.258 |

Capped CER จำกัดเพดานรายใบไว้ที่ 100% เพื่อไม่ให้ใบที่วนลูปดึงค่าเฉลี่ยทั้งตารางพัง ค่าเฉลี่ยแบบไม่จำกัดเพดานบนชุดนี้สูงเกิน 195% เพราะอาการวนลูปบนหน้าหลายบรรทัดและข้อความตัวเลขสั้น

### เทียบโมเดลขนาดเล็กบน Hugging Face (`iApp` val subset `n=58`: `BEST 2019` 20 ใบ + `Wang` 38 ใบ)

| โมเดล | อุปกรณ์ | Exact match (%) | Mean CER (%) | Median CER (%) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_th_085b` (2A, 853M) | L4 GPU | 44.83 | 10.22 | 1.87 | 830.1 |
| `ovisocr3_th_085b_v2` (2A-v2, 853M) | L4 GPU | 43.10 | 11.36 | 3.17 | 801.1 |
| `openthaigpt/thai-trocr` ONNX (103M, greedy) | CPU | 1.72 | 79.92 | 85.98 | 1,072.2 |
| `iapp/OpenThai2.2-OCR-Text` `rec.onnx` (~0.6M) | CPU | 0.00 | 81.60 | 93.75 | 11.5 |
| `imsobluu/thai-line-ocr` `w<=320` (2.2 MB) | CPU | 0.00 | 85.78 | 91.68 | 50.5 |
| `imsobluu/thai-line-ocr` dynamic (2.2 MB) | CPU | 0.00 | 86.91 | 94.12 | 51.9 |

`thai-trocr` วัดจาก `satjawat/thai-trocr-onnx` แบบ greedy (ย่อภาพบรรทัดยาวลง 384x384) ไม่ใช่ beam search (`num_beams=4`) ส่วน `OpenThai2.2` และ `imsobluu` ออกแบบมาสำหรับตัวพิมพ์

### ข้อค้นพบหลักและแผนถัดไป

- การตัด vocab แบบรักษา BPE merge closure โดยไม่เทรนเพิ่ม (248,320 เหลือ 45,299 tokens) ลดพารามิเตอร์ลง 207.89M (-24.37%), กำจัดอักษรจีนหลุดเป็น 0 ทั้งสองชุด, ลด latency บน `iApp` val จาก 850.5 ms เหลือ 794.8 ms และลด CER บน `iApp` val จาก 9.41% เหลือ 8.07% (`BEST 2019` จาก 23.03% เหลือ 17.27%)
- การทดสอบใบงานนักเรียนทั้งหน้าด้วยตัวช่วย ONNX Apache-2.0 รวม 4.2 MB (`det.onnx` 1.78 MB และ `rec.onnx` 2.39 MB จาก `iapp/OpenThai2.2-OCR-Text-20261127` แยกบรรทัดตัวพิมพ์ที่ค่ามั่นใจ >= 0.88) บน 38 บรรทัด (ตัวพิมพ์ 12, ลายมือ 26): รุ่น `L24` (645M) ใช้ 10.08 วินาที (VRAM 2.46 GB, อ่านประโยคลายมือถูกเป๊ะ 8 ประโยค) เทียบกับ `L16` (479M) ที่ใช้ 7.63 วินาที (VRAM 2.15 GB, ถูกเป๊ะ 6 ประโยค)
- ตอนนี้ `ovisocr3_th_vocab45k` (645M) เป็นรุ่นที่เสถียรสุดในภาพรวม ส่วน `ovisocr3_th_16l_vocab45k` (479M, recovery SFT 73.5 นาที, เก็บบล็อก `[0, 1, 3, 5]`) ได้ผล `iApp` val เทียบเท่า 2A (Mean 7.52%, Micro-CER 5.67%, VRAM 1.26 GB) แต่จำคำและชื่อจังหวัดจาก `iApp` มากเกินไปเมื่อเจอบททดสอบนอกชุดและเศษกล่องใบงาน
- แผนถัดไป: เทรน `L16` ต่อด้วยข้อมูลผสม (`iApp` บรรทัดเดี่ยว 1x, หน้าหลายบรรทัดสังเคราะห์จาก `iApp` train, ตัวพิมพ์/ตัวเลข/อังกฤษสังเคราะห์ และสุ่ม prompt) ร่วมกับ logit KD จากครู `L24` จากนั้นทดลองรุ่น `12L` (~396M) และวัดจริงบน RTX 5060 (8 GB)

## Notebooks

| ไฟล์ | หน้าที่ | Colab |
| :--- | :--- | :---: |
| [`phase1_ovis_handwriting_baseline.ipynb`](notebooks/phase1_ovis_handwriting_baseline.ipynb) | นับพารามิเตอร์ แบ่ง split 90/10 และวัด baseline CER | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase1_ovis_handwriting_baseline.ipynb) |
| [`phase2a_train_ovisocr3_th.ipynb`](notebooks/phase2a_train_ovisocr3_th.ipynb) | Full `bf16` SFT ของ `OvisOCR3` (0.85B, 1 epoch) | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2a_train_ovisocr3_th.ipynb) |
| [`phase2a_v2_polish_ovisocr3_th.ipynb`](notebooks/phase2a_v2_polish_ovisocr3_th.ipynb) | เทรนต่อจาก 2A โดยเพิ่ม `BEST 2019` 2 เท่า | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2a_v2_polish_ovisocr3_th.ipynb) |
| [`phase2c_trim_vocab.ipynb`](notebooks/phase2c_trim_vocab.ipynb) | ตัด vocab ไทยและอังกฤษแบบรักษา BPE closure (248K เหลือ 45K, 645M) | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2c_trim_vocab.ipynb) |
| [`phase2b_prune_layers_060b.ipynb`](notebooks/phase2b_prune_layers_060b.ipynb) | ตัด LM จาก 645M เหลือ 16L (479M) หรือ 12L (~396M) | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2b_prune_layers_060b.ipynb) |
| [`phase3_eval_unseen.ipynb`](notebooks/phase3_eval_unseen.ipynb) | วัดผล unseen บน `ThaiOCRBench` (209 ตัวอย่าง) | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase3_eval_unseen.ipynb) |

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
