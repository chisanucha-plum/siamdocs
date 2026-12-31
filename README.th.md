<p align="center">
  <img src="assets/logo.svg" width="96" alt="SiamDoc Logo" />
</p>

<h1 align="center">SiamDoc</h1>

<p align="center">
  <b>โมเดล VLM ภาษาไทยสำหรับสกัดเอกสารการเงินและตรวจงาน coding บนการ์ดจอ 8 GB</b><br/>
  Fine-tune <code>Qwen3-VL-4B</code> ด้วย QLoRA · แปลงเป็น <code>GGUF Q4_K_M</code> สำหรับ <code>llama.cpp</code>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0F3D3E" alt="License" /></a>
  <img src="https://img.shields.io/badge/base-Qwen3--VL--4B-14B8A6" alt="Base Model" />
  <img src="https://img.shields.io/badge/deploy-llama.cpp%20%7C%20Q4__K__M-F59E0B" alt="GGUF Q4_K_M" />
  <a href="https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/siamdoc_colab_qlora.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Train in Colab" /></a>
  <a href="https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/eval_siamdoc_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Eval%20Benchmark-F9AB00?logo=googlecolab&logoColor=white" alt="Eval in Colab" /></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>ภาษาไทย</b>
</p>

---

## ภาพรวม

SiamDoc บีบอัดโมเดลให้เหลือเพียง **~3.1 GB** (`2.3 GB` LLM + `797 MB` `mmproj-f16`) เพื่อรันแบบ **offline** บน **NVIDIA RTX 5060 (8 GB VRAM)** ครอบคลุม 2 โจทย์:

- **`thai_doc`** — ใบกำกับภาษี / ใบเสร็จ / ใบส่งของ → strict JSON ([schema_doc.json](configs/schema_doc.json))
- **`code_grade`** — ภาพแคปหน้าจอ IDE/Terminal และไฟล์โค้ด/PDF (Hybrid Router — โค้ดส่งเป็นข้อความตรง ๆ) → คะแนนตาม Rubric + ฟีดแบ็กภาษาไทย ([schema_code_grade.json](configs/schema_code_grade.json))

## ผลเทรนล่าสุด (Netra Baseline — `direct_json`)

เทรนบน **NVIDIA L4 (22 GB)** (`bf16`, `max_pixels=802816`, LoRA `r=16`, `33.08M` / `0.74%` params) ด้วยข้อมูล 500 train / 60 val จาก [`botnick/Netra-Thai-Accounting-Synth`](https://huggingface.co/datasets/botnick/Netra-Thai-Accounting-Synth) (`CC BY-SA 4.0`, ตรวจผ่าน Mod-11 Tax ID และ Schema 100%)

| Epoch | Train Loss | Val Loss (60 รูป) | ไฟล์ที่ได้ |
| :---: | :---: | :---: | :--- |
| 1 | `0.0702` *(step 30)* | `0.0532` | — |
| 2 | `0.0373` *(step 60)* | `0.0414` | `checkpoint-64` |
| **3** | **`0.0247`** *(step 90)* | **`0.0402`** | `siamdoc-llm-Q4_K_M.gguf` (`2.3 GB`) + `mmproj-model-f16.gguf` (`797.4 MB`) |

> รอบถัดไปรองรับ CoT distillation จาก **Muse Glimmer 1.5 (30B)** (`<think>` + `<json>`) ผ่าน `scripts/distill.py`

## ตาราง Benchmark

> วัดผลผ่าน `llama.cpp` (`-c 4096 -ngl -1 --flash-attn on -ctk q8_0 -ctv q8_0`) บน **NVIDIA L4 (22 GB)** ด้วยชุดข้อมูลสังเคราะห์ `val.jsonl` 60 รูป (`validation` split ของ Netra) — ผลบน **RTX 5060 (8 GB)** และรอบ CoT จาก **Muse Glimmer 1.5 (30B)** จะเติมเพิ่มเมื่อรันจริง

| Model | Params / Quant | Mode | Micro-F1 (%) ↑ | Line-Item F1 (%) ↑ | Strict JSON (%) ↑ | Median TTFT (ms) ↓ | Peak VRAM (GB) ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Muse Glimmer 1.5** *(Teacher)* | 30B / — | CoT + JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(Zero-shot)*\* | 4B / Q4_K_M | Direct JSON | `8.04` | `0.00` | `0.00` | `1,147.9` | `4.81` |
| **SiamDoc-4B** *(Unconstrained)* | 4B / Q4_K_M | Direct JSON | **`83.29`** | **`98.16`** | **`96.67`** | **`1,105.1`** | **`4.81`** |
| **SiamDoc-4B** *(GBNF Schema)* | 4B / Q4_K_M | Direct JSON | **`83.29`** | **`98.16`** | **`96.67`** | `1,121.0` | **`4.81`** |

*\*Header Macro-F1: `7.77%` (Zero-shot) เทียบ `84.58%` (SiamDoc-4B) · เวลารวมต่อใบ (median): `13.60 s` (Zero-shot) เทียบ `5.47 s` (SiamDoc-4B unconstrained) / `5.51 s` (GBNF) · ค่า `0.00%` ของ Zero-shot เกิดจากการตั้งชื่อ key เอง (เช่น `invoice_no`, `vendor_name`, `doc_type` ภาษาไทย) ไม่ใช่เพราะอ่านภาพไม่ออก (รอวัด `Zero-shot + GBNF` แยกเพิ่มเติม) · อีก 2 ใบที่ตกของ SiamDoc (`58/60`) คือเบอร์โทร 10 หลักหลุดเข้า `buyer_tax_id` โดย GBNF ของ `llama.cpp` ไม่ได้บังคับ regex `^\d{13}$`*

**สรุป F1 รายฟิลด์ (SiamDoc-4B):** `doc_number` `100.0%` · `currency` `100.0%` · `subtotal` / `grand_total` `98.3%` · `buyer_tax_id` `96.8%` · `vat_amount` `96.7%` · `doc_type` `95.0%` · `seller_tax_id` `88.7%` (ตอบ `null` 11 ใบที่ฟอร์แมตคล้ายเบอร์โทร) · `issue_date` `66.7%` (วัน/เดือนเพี้ยน) · `seller_name` `53.3%` · `buyer_name` `36.7%` (ส่วนใหญ่เพี้ยนสระ/วรรณยุกต์ 1–2 ตัวเมื่อคิดแบบ exact match) · `line_item_f1` (`98.16%`, `1,068/1,088`) คิดแบบ exact match หลัง Hungarian row matching

## วิธีเริ่มต้นใช้งาน

```bash
# ติดตั้งและรันเทสต์ / lint
pip install -e ".[dev]"
make test && make lint

# รันใช้งานบน RTX 5060 (8 GB VRAM) ผ่าน llama.cpp
llama-server -m siamdoc-llm-Q4_K_M.gguf --mmproj mmproj-model-f16.gguf \
  --jinja -c 4096 -ngl -1 -ctk q8_0 -ctv q8_0

# วัดผลและตรวจก่อนอัปโหลดขึ้น Hugging Face Hub
make eval RUN_NAME=qwen3vl_4b
python scripts/push_hub.py --folder outputs/gguf \
  --repo-id chisanucha-plum/siamdoc-qwen3vl-4b-gguf --artifact-type gguf --dry-run
```

## โครงสร้างโปรเจกต์

```text
├── assets/logo.svg        # โลโก้ SVG
├── configs/               # JSON schemas และ YAML สำหรับ distill, QLoRA, llama.cpp
├── src/siamdoc/           # ไลบรารี: io, normalizer, filters, metrics, dataset, bench
├── scripts/               # CLI: prepare_netra, split, distill, filter, train, export, eval, push_hub
├── notebooks/             # Colab สำหรับเทรน QLoRA และ benchmark GGUF
├── hub/MODEL_CARD.md      # เทมเพลต Model Card สำหรับ Hugging Face Hub
├── report/                # รายงาน LaTeX (3–5 หน้า)
└── tests/                 # ชุดทดสอบ pytest (11 tests)
```

## แหล่งอ้างอิง

- [llama.cpp](https://github.com/ggml-org/llama.cpp) · [PyThaiNLP](https://pythainlp.org/) · [SciPy](https://docs.scipy.org/) · [HF Model Cards](https://huggingface.co/docs/hub/model-cards) · [HF Upload Guide](https://huggingface.co/docs/huggingface_hub/guides/upload)

## ความเป็นส่วนตัว (PDPA) และสัญญาอนุญาต

ไฟล์เอกสารและงานนักเรียนดิบถูก gitignore แล้ว (`data/raw/*`, `data/splits/*`, `data/distilled/*`) แนะนำแฮชรหัสนักเรียนด้วย `siamdoc.io.anonymize_student_id()` · โค้ดใช้สัญญาอนุญาต **Apache-2.0** ([LICENSE](LICENSE)) ส่วนข้อมูลเทรนชุด Netra ใช้ **`CC BY-SA 4.0`**
