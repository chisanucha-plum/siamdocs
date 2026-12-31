# SiamDoc

[English](README.md) | **ภาษาไทย**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chisanucha-plum/siamdoc/blob/main/notebooks/siamdoc_colab_qlora.ipynb)

โปรเจกต์วิจัยอิสระด้าน **Structured Thai Document Extraction** (สกัดข้อมูลเอกสารภาษาไทยจากภาพเป็น Strict JSON) ด้วยเทคนิค **VLM Knowledge Distillation** — ถ่ายทอดความรู้จาก **Muse Glimmer 1.5 (30B)** (CoT + Strict JSON) ไปยัง **Qwen3-VL-4B / 8B** ด้วย QLoRA และแปลงเป็น **GGUF Q4_K_M** เพื่อรันจริงบน **NVIDIA RTX 5060 (8 GB VRAM)** ผ่าน `llama.cpp`

> อ่านพิมพ์เขียวฉบับเต็มและรายการจุดเสี่ยง (Pitfalls) ได้ที่ [docs/blueprint.md](docs/blueprint.md)

## ขอบเขตโปรเจกต์

- **โจทย์ (Dual-Schema Multi-Task VLM):**
  1. `thai_doc`: สกัดข้อมูลเอกสารการเงินภาษาไทย (`tax_invoice`, `receipt`, `delivery_note`) ตาม `configs/schema.json`
  2. `code_grade`: ตรวจงานเขียนโปรแกรมของนักเรียนจาก **ภาพแคปหน้าจอ IDE/Terminal** และ **ไฟล์โค้ด / PDF** (ใช้ Hybrid Input Router — ส่ง source code เป็นข้อความตรง ๆ ไม่แปลงเป็นภาพ) ตาม `configs/schema_code_grade.json`
- **Teacher Model:** `Muse Glimmer 1.5 (30B)` สร้างเป้าหมายแบบ `<think>` (CoT) + `<json>` พร้อมคัดกรองด้วย Rejection Sampling แยกตามโจทย์
- **Student Model:** `Qwen3-VL-4B-Instruct` (โมเดลหลักสำหรับ 8 GB VRAM) และ `Qwen3-VL-8B-Instruct` (Ablation)
- **Target Inference Hardware:** NVIDIA RTX 5060 (8 GB VRAM) ผ่าน `llama.cpp` (`Q4_K_M` LLM + `mmproj` ระดับ `F16` หรือ `Q8_0`)

## โครงสร้างโฟลเดอร์

```text
siamdoc/
├── configs/                # JSON Schema กลาง และ YAML configs สำหรับ distill / train / llama.cpp
├── data/
│   ├── raw/                # รูปเอกสารต้นฉบับ (gitignore เพื่อกันข้อมูลส่วนบุคคล/PDPA)
│   ├── splits/             # ผลแบ่ง Train/Val/Test ตาม template_id + split_audit.json
│   ├── distilled/          # ผลลัพธ์จาก Teacher + rejection_stats.json
│   └── scripts/            # สคริปต์แบ่ง split, distill และ rejection sampling
├── train/                  # Dataset collator, QLoRA trainer, LoRA merge และ GGUF export
├── eval/                   # ตัว Normalize ภาษาไทย, ตัววัด F1/Hungarian, benchmark llama.cpp
├── report/                 # โครงรายงาน LaTeX 3–5 หน้า, figures/, tables/
├── docs/blueprint.md       # พิมพ์เขียวโปรเจกต์ฉบับเต็ม
└── tests/                  # Unit tests (normalizer, schema, split leakage, filter, metrics)
```

## วิธีเริ่มต้นใช้งาน (Quickstart)

```bash
# 1. ติดตั้ง dependencies พื้นฐาน + dev
pip install -e ".[dev]"

# 2. รันชุดทดสอบ
make test

# 3. แบ่ง Train/Val/Test ระดับ template_id (กัน Data Leakage)
python data/scripts/make_splits.py --manifest data/raw/manifest.jsonl --out-dir data/splits

# 4. สร้างข้อมูล Distillation จาก 30B Teacher และคัดกรองด้วย Rejection Sampling
export TEACHER_BASE_URL="http://localhost:8000/v1"
export TEACHER_API_KEY="YOUR_KEY"
make distill
make filter

# 5. เทรน Student ด้วย QLoRA (แนะนำบน GPU 16–24 GB เช่น RTX 4090 / Colab L4)
pip install -e ".[train]"
make train-4b

# 6. Merge LoRA และแปลงเป็น GGUF Q4_K_M + mmproj F16
make merge BASE_MODEL=Qwen/Qwen3-VL-4B-Instruct ADAPTER_DIR=outputs/qwen3vl_4b_siamdoc MERGED_DIR=merged/qwen3vl_4b_siamdoc
bash train/export_gguf.sh merged/qwen3vl_4b_siamdoc outputs/gguf /path/to/llama.cpp

# 7. ตรวจไฟล์และอัปโหลดโมเดลขึ้น Hugging Face Hub
pip install -e ".[hub]"
python train/push_to_hub.py --folder outputs/gguf --repo-id chisanucha-plum/siamdoc-qwen3vl-4b-gguf --artifact-type gguf --dry-run

# 8. วัดผลบน Test Templates และ Benchmark บน RTX 5060 (8 GB VRAM)
make eval RUN_NAME=qwen3vl_4b_direct_json
```

## ตาราง Benchmark (สำหรับกรอกผลจริง)

| Model | Params / Quant | Mode | Field-level Micro-F1 (%) ↑ | Line-Item F1 (%) ↑ | Strict JSON Validity (%) ↑ | Median TTFT (ms) ↓ | Peak VRAM (GB) ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Muse Glimmer 1.5** *(Teacher)* | 30B (API / BF16) | CoT + JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(Zero-shot)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(SiamDoc Distilled)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(SiamDoc Distilled)* | 4B / Q4_K_M | CoT + JSON | — | — | — | — | — |
| **Qwen3-VL-8B** *(Zero-shot)* | 8B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **Qwen3-VL-8B** *(SiamDoc Distilled)* | 8B / Q4_K_M | Direct JSON | — | — | — | — | — |

> แนะนำให้รายงานทั้ง **Unconstrained Validity** (ความสามารถจริงของโมเดลหลัง Distillation) และ **Constrained (GBNF JSON Schema)** แยกกัน

## แหล่งอ้างอิง

- [llama.cpp](https://github.com/ggml-org/llama.cpp) — การแปลง VLM เป็น GGUF แบบ 2 ขั้นตอน (`--mmproj`), `llama-quantize`, `llama-server`
- [Hugging Face Model Cards](https://huggingface.co/docs/hub/model-cards) และ [Upload Guide](https://huggingface.co/docs/huggingface_hub/guides/upload)
- [PyThaiNLP](https://pythainlp.org/) — การ normalize ภาษาไทย (`pythainlp.util.normalize`)
- [SciPy](https://docs.scipy.org/) — Hungarian matching (`scipy.optimize.linear_sum_assignment`)

## ความเป็นส่วนตัว (PDPA) และสัญญาอนุญาต

- **PDPA:** โฟลเดอร์ `data/raw/*` ถูกใส่ไว้ใน `.gitignore` แล้ว ห้าม commit ภาพเอกสารจริงที่มีเลขผู้เสียภาษี ชื่อลูกค้า หรือลายเซ็นโดยไม่ผ่านการลบข้อมูลระบุตัวตนหรือได้รับความยินยอม
- **Code License:** Apache-2.0 ([LICENSE](LICENSE))
- **Dataset Metadata License:** CC-BY-4.0 (เมื่อมีการเผยแพร่แยก)
