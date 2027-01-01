<p align="center">
  <img src="assets/logo.svg" width="84" alt="SiamDoc logo" />
</p>

<h1 align="center">SiamDoc</h1>

<p align="center">
  โมเดล OCR ลายมือภาษาไทยที่บีบอัดจาก <code>ATH-MaaS/OvisOCR3</code> (0.85B เหลือ 0.48B, Apache-2.0)
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-132A46" alt="Apache-2.0 license" /></a>
  <img src="https://img.shields.io/badge/base-OvisOCR3%200.85B-2A7F8E" alt="Base model OvisOCR3" />
  <img src="https://img.shields.io/badge/models-0.65B%20%7C%200.48B-475569" alt="Compressed checkpoints 0.65B and 0.48B" />
</p>

<p align="center">
  <a href="README.md">English</a> · <b>ภาษาไทย</b>
</p>

SiamDoc นำ [`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3) (852.99M) มาเทรนอ่านลายมือไทยบน NVIDIA L4 ใบเดียวด้วย [`iapp/thai_handwriting_dataset`](https://huggingface.co/datasets/iapp/thai_handwriting_dataset) (12,194 บรรทัด train / 100 val แบ่ง 90/10 แบบไม่ซ้ำประโยค) แล้วบีบอัดด้วยการตัด vocab ไทยและอังกฤษแบบรักษา BPE closure (248K เหลือ 45K tokens) ร่วมกับการตัดชั้น LM แบบ ShortGPT (24 เหลือ 16 layers โดยเก็บ ViT 100.59M ครบ) ส่วนงานสกัดใบกำกับภาษีรุ่นแรกเก็บไว้ที่แท็ก [`v1-netra-invoice`](https://github.com/chisanucha-plum/siamdocs/releases/tag/v1-netra-invoice)

## สถาปัตยกรรมและกราฟเทียบผล

![สถาปัตยกรรม SiamDoc Hybrid Thai OCR](docs/architecture.png)

![กราฟ scatter เทียบความแม่นและความเร็ว](docs/tradeoff-scatter.png)

*กราฟ scatter เทียบทุกโมเดลบนชุด `iApp` validation เดียวกัน 58 บรรทัด (`BEST 2019` 20 + `Wang` 38) โดย `thai-trocr` ใช้ ONNX แบบ greedy (`satjawat/thai-trocr-onnx`) และ `OpenThai2.2 rec` เน้นตัวพิมพ์*

## ผลทดสอบ

### ชุด `iApp` validation (`n=100`, NVIDIA L4)

| รุ่น | ขนาด | LM / Vocab | Exact (%) | Mean CER (%) | Median (%) | Micro (%) | Latency (ms) | VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | 853M | 24L / 248K | 0.00 | 96.75 | 51.61 | 87.06 | 1,069.1 | 2.33 |
| `ovisocr3_th_085b` (2A) | 853M | 24L / 248K | 43.00 | 7.50 | 1.87 | 5.90 | 855.6 | 5.11* |
| `ovisocr3_th_085b_v2` (2A-v2) | 853M | 24L / 248K | 43.00 | 9.41 | 2.80 | 7.88 | 850.5 | 2.55 |
| `ovisocr3_th_vocab45k` (2C, 0-step) | 645M | 24L / 45K | 44.00 | 8.07 | 2.46 | 6.84 | 794.8 | 3.16 |
| `ovisocr3_th_16l_vocab45k` (2B) | 479M | 16L / 45K | 39.00 | 7.52 | 2.13 | 5.67 | 554.5 | 1.26 |

*วัดต่อจาก training ทันที หากโหลดมา inference อย่างเดียวใช้ประมาณ 2.33 GB แผนถัดไปคือ `12L` (~396M)

### ชุด unseen `ThaiOCRBench` handwritten (`n=209`, CC BY-SA 4.0)

| รุ่น | ขนาด | Exact (%) | Capped CER (%) | Median (%) | CJK หลุด | Latency (ms) | VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | 853M | 0.48 | 84.09 | 91.30 | 4 | 1,200.5 | 5.15 |
| `ovisocr3_th_085b` (2A) | 853M | 1.44 | 65.42 | 78.48 | 0 | 694.6 | 3.56 |
| `ovisocr3_th_085b_v2` (2A-v2) | 853M | 2.87 | 62.06 | 71.43 | 1 | 690.2 | 3.56 |
| `ovisocr3_th_vocab45k` (2C, 0-step) | 645M | 2.87 | 62.41 | 75.00 | 0 | 701.2 | 3.15 |
| `ovisocr3_th_16l_vocab45k` (2B) | 479M | 0.00 | 84.34 | 90.62 | 0 | 444.4 | 1.26 |

*Capped CER จำกัดเพดานรายใบไว้ที่ 100% เพื่อไม่ให้ใบที่วนลูปดึงค่าเฉลี่ยพัง ส่วน `bypkt/thai_handwritten_datasets` ถูกตัดออกเพราะข้อความซ้ำกับ `iApp` ทั้งหมด 10,000/10,000 แถว*

### สรุปสั้น

- **รุ่นที่เสถียรสุดในภาพรวม:** `0.65B` (`ovisocr3_th_vocab45k`) ลดพารามิเตอร์ลง 207.89M (-24.4%) โดยไม่เทรนเพิ่ม กำจัดอักษรจีนหลุดเป็น 0 ลด `iApp` val CER จาก 9.41% เหลือ 8.07% และรักษาคะแนน unseen บน `ThaiOCRBench`
- **รุ่นเล็กและเร็วสุด:** `0.48B` (`ovisocr3_th_16l_vocab45k`, เก็บบล็อก `[0, 1, 3, 5]`) รันที่ 555 ms กิน VRAM 1.26 GB และได้ `iApp` val CER 7.52% (Micro-CER 5.67%) แต่จำคำจาก `iApp` มากเกินไปบน `ThaiOCRBench`
- **ทดสอบใบงานเต็มหน้า:** ใช้ตัวช่วย ONNX Apache-2.0 รวม 4.2 MB (`det.onnx` + `rec.onnx` จาก `iapp/OpenThai2.2-OCR-Text-20261127`, แยกตัวพิมพ์ที่ค่ามั่นใจ >= 0.88) อ่านใบงานนักเรียน 38 บรรทัดใน 10.08 วินาที (`0.65B`, ถูกเป๊ะ 8 ประโยคลายมือ) และ 7.63 วินาที (`0.48B`, ถูกเป๊ะ 6 ประโยค)
- **ขั้นถัดไป:** เทรน `0.48B` ต่อด้วยชุดข้อมูลผสมและ logit KD จากครู `0.65B` ทดลอง `12L` (~396M) และวัดจริงบน RTX 5060 (8 GB)

## Notebooks

| ไฟล์ | หน้าที่ | Colab |
| :--- | :--- | :---: |
| [`phase1_ovis_handwriting_baseline.ipynb`](notebooks/phase1_ovis_handwriting_baseline.ipynb) | นับพารามิเตอร์ แบ่ง split 90/10 และวัด baseline CER | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase1_ovis_handwriting_baseline.ipynb) |
| [`phase2a_train_ovisocr3_th.ipynb`](notebooks/phase2a_train_ovisocr3_th.ipynb) | Full `bf16` SFT (0.85B, 1 epoch) | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2a_train_ovisocr3_th.ipynb) |
| [`phase2a_v2_polish_ovisocr3_th.ipynb`](notebooks/phase2a_v2_polish_ovisocr3_th.ipynb) | เทรนต่อจาก 2A เพิ่ม `BEST 2019` 2 เท่า | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2a_v2_polish_ovisocr3_th.ipynb) |
| [`phase2c_trim_vocab.ipynb`](notebooks/phase2c_trim_vocab.ipynb) | ตัด vocab ไทย/อังกฤษแบบ BPE closure (248K เหลือ 45K, 0.65B) | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2c_trim_vocab.ipynb) |
| [`phase2b_prune_layers_060b.ipynb`](notebooks/phase2b_prune_layers_060b.ipynb) | ตัดชั้น LM แบบ ShortGPT (16L 0.48B / 12L ~0.40B) | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase2b_prune_layers_060b.ipynb) |
| [`phase3_eval_unseen.ipynb`](notebooks/phase3_eval_unseen.ipynb) | วัดผล unseen บน `ThaiOCRBench` (209 ตัวอย่าง) | [เปิด](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/phase3_eval_unseen.ipynb) |

## การใช้งานและสัญญาอนุญาต

```bash
pip install -e ".[dev]"
make test && make lint
python scripts/push_hub.py --folder outputs/ovisocr3_th_vocab45k \
  --repo-id chisanucha-plum/siamdoc-ovisocr3-th --artifact-type merged --dry-run
```

ห้าม commit รูปใบงานนักเรียนดิบ ให้ครอปชื่อ/รหัสออกในเครื่องและแฮชด้วย `siamdoc.io.anonymize_student_id()` โค้ดใน repo นี้, `ATH-MaaS/OvisOCR3`, `iapp/thai_handwriting_dataset` และตัวช่วย ONNX จาก `OpenThai2.2` ใช้สัญญาอนุญาต Apache-2.0 ดูรายละเอียดใน [LICENSE](LICENSE)
