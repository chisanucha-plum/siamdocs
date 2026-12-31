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

> รัน [Eval Colab notebook](https://colab.research.google.com/github/chisanucha-plum/siamdocs/blob/main/notebooks/eval_siamdoc_colab.ipynb) (หรือ `scripts/eval.py` บน RTX 5060) เพื่อเติมตัวเลขจริง

| Model | Params / Quant | Mode | Micro-F1 (%) ↑ | Line-Item F1 (%) ↑ | Strict JSON (%) ↑ | Median TTFT (ms) ↓ | Peak VRAM (GB) ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Muse Glimmer 1.5** *(Teacher)* | 30B / — | CoT + JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(Zero-shot)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **SiamDoc-4B** *(Unconstrained)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **SiamDoc-4B** *(GBNF Schema)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |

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
