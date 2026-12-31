# SiamDoc

[English](README.md) | **ภาษาไทย**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chisanucha-plum/siamdoc/blob/main/notebooks/siamdoc_colab_qlora.ipynb)

โปรเจกต์วิจัยอิสระด้าน **Dual-Task VLM Knowledge Distillation** — ถ่ายทอดความรู้จาก **Muse Glimmer 1.5 (30B)** ไปยัง **Qwen3-VL-4B / 8B** ด้วย QLoRA และแปลงเป็น **GGUF `Q4_K_M`** เพื่อรันจริงบน **NVIDIA RTX 5060 (8 GB VRAM)** ผ่าน `llama.cpp`

1. **`thai_doc`:** สกัดข้อมูลเอกสารการเงินไทย (`tax_invoice`, `receipt`, `delivery_note`) → JSON (`configs/schema_doc.json`)
2. **`code_grade`:** ตรวจงานเขียนโปรแกรมนักเรียนจาก **ภาพแคปหน้าจอ IDE/Terminal** และ **ไฟล์โค้ด / PDF** (Hybrid Router — โค้ดส่งเป็น text ตรง ๆ ไม่แปลงเป็นภาพ) → คะแนนตาม Rubric + ฟีดแบ็กไทย (`configs/schema_code_grade.json`)

## โครงสร้างโปรเจกต์

```text
siamdoc/
├── configs/                # Schemas และ YAML configs (distill, QLoRA 4B/8B, llama.cpp)
├── src/siamdoc/            # โค้ดไลบรารีหลัก (io, normalizer, filters, metrics, dataset, bench)
├── scripts/                # CLI บาง ๆ เรียกใช้งานตรง (split, distill, filter, train, export, eval, push_hub)
├── notebooks/              # Google Colab QLoRA + GGUF + HF Hub export
├── hub/MODEL_CARD.md       # Model Card template สำหรับ Hugging Face Hub
├── report/                 # รายงานวิจัย LaTeX 3–5 หน้า
├── data/                   # manifest.example.jsonl (raw/splits/distilled ถูก gitignore)
├── docs/blueprint.md       # พิมพ์เขียวตั้งต้น
└── tests/                  # ชุดทดสอบหลัก 3 ไฟล์ (doc pipeline, code grade, release)
```

## วิธีรัน (Quickstart)

```bash
pip install -e ".[dev]"
make test && make lint

# 1. แบ่งข้อมูลแบบกัน Leakage (template_id / assignment_id)
make split MANIFEST=data/raw/manifest.jsonl

# 2. สร้างข้อมูลจาก Teacher 30B และคัดกรองด้วย Rejection Sampling
export TEACHER_BASE_URL="http://localhost:8000/v1" TEACHER_API_KEY="YOUR_KEY"
make distill && make filter
make distill-code && make filter-code

# 3. เทรน QLoRA (หรือกดปุ่ม Open in Colab ด้านบน)
pip install -e ".[train]"
make train-4b

# 4. Merge LoRA + export GGUF Q4_K_M + mmproj F16 (ห้ามต่ำกว่า Q8_0)
python scripts/export.py --base Qwen/Qwen3-VL-4B-Instruct --adapter outputs/qwen3vl_4b_siamdoc \
  --merged-out merged/qwen3vl_4b --gguf-out outputs/gguf --llama-cpp-dir /path/to/llama.cpp

# 5. วัดผลบน RTX 5060 (8 GB VRAM) และเตรียมขึ้น Hugging Face Hub
make eval RUN_NAME=qwen3vl_4b
make eval-code RUN_NAME=qwen3vl_4b
python scripts/push_hub.py --folder outputs/gguf --repo-id chisanucha-plum/siamdoc-qwen3vl-4b-gguf --artifact-type gguf --dry-run
```

## ตาราง Benchmark (สำหรับกรอกผลจริง)

| Model | Params / Quant | Mode | Micro-F1 (%) ↑ | Line-Item F1 (%) ↑ | Strict JSON (%) ↑ | Median TTFT (ms) ↓ | Peak VRAM (GB) ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Muse Glimmer 1.5** *(Teacher)* | 30B (API / BF16) | CoT + JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(Zero-shot)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(SiamDoc)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(SiamDoc)* | 4B / Q4_K_M | CoT + JSON | — | — | — | — | — |
| **Qwen3-VL-8B** *(SiamDoc)* | 8B / Q4_K_M | Direct JSON | — | — | — | — | — |

## แหล่งอ้างอิง

- [llama.cpp](https://github.com/ggml-org/llama.cpp) — การแปลง VLM เป็น GGUF แบบ 2 ขั้นตอน (`--mmproj`), `llama-quantize`, `llama-server`
- [Hugging Face Model Cards](https://huggingface.co/docs/hub/model-cards) และ [Upload Guide](https://huggingface.co/docs/huggingface_hub/guides/upload)
- [PyThaiNLP](https://pythainlp.org/) — `pythainlp.util.normalize`
- [SciPy](https://docs.scipy.org/) — `scipy.optimize.linear_sum_assignment`

## ความเป็นส่วนตัว (PDPA) และสัญญาอนุญาต

ไฟล์เอกสารและงานนักเรียนดิบถูก gitignore แล้ว (`data/raw/*`, `data/splits/*`, `data/distilled/*.jsonl`) ควรแฮชรหัสนักเรียนด้วย `siamdoc.io.anonymize_student_id()` ก่อนเก็บเข้าชุดเทรน สัญญาอนุญาตโค้ด: **Apache-2.0** ([LICENSE](LICENSE))
