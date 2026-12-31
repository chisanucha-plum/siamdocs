# SiamDoc: Independent Research & Open-Source Release Blueprint

> **Structured Thai Document Extraction via VLM Knowledge Distillation**
> - **Project Name:** `SiamDoc`
> - **Task:** Structured Thai Document Extraction (Document Image → Strict JSON)
> - **Document Types:** ใบกำกับภาษี (`tax_invoice`), ใบเสร็จรับเงิน (`receipt`), ใบส่งของ (`delivery_note`)
> - **Baseline Dataset Assumption:** `600` หน้า จาก `30` เทมเพลต (ปรับสัดส่วนตามจำนวนจริงได้ทันทีด้วยสูตรในหัวข้อที่ 3)
> - **Teacher Model:** `Muse Glimmer 1.5 (30B)` — สร้างเป้าหมายแบบ `<think>` (CoT) + Strict JSON
> - **Student Model:** `Qwen3-VL-4B-Instruct` (Primary สำหรับ 8 GB VRAM) และ `Qwen3-VL-8B-Instruct` (Optional Ablation) เทรนด้วย QLoRA
> - **Target Inference Hardware:** NVIDIA RTX 5060 (8 GB VRAM) ผ่าน `llama.cpp` (`GGUF Q4_K_M`)
> - **Core Metrics:** Field-level F1 (Micro/Macro), Strict JSON Validity (%), TTFT (ms), Peak VRAM (GB) เทียบกับ Zero-shot Student และ 30B Teacher

---

## 1. Repository Structure (พร้อมปล่อยบน GitHub)

ออกแบบให้แยก Concern ชัดเจน Reproducible ได้ตั้งแต่ raw images → distillation → training → GGUF export → evaluation → technical report:

```text
siamdoc/
├── README.md                          # Overview, Quickstart, Benchmark Table, Model Card links
├── LICENSE                            # Apache-2.0 (Code) / CC-BY-4.0 (Dataset metadata)
├── pyproject.toml                     # Dependencies (uv / pip) แยกกลุ่ม train, eval, distill
├── Makefile                           # คำสั่งลัด: make split, make distill, make train, make eval
├── configs/
│   ├── schema.json                    # JSON Schema กลาง (Draft 2020-12)
│   ├── distill_teacher.yaml           # API/vLLM config + sampling params สำหรับ 30B Teacher
│   ├── qlora_qwen3vl_4b.yaml          # Training hyperparams สำหรับ Qwen3-VL-4B
│   ├── qlora_qwen3vl_8b.yaml          # Training hyperparams สำหรับ Qwen3-VL-8B (Ablation)
│   └── llamacpp_rtx5060.yaml          # Inference flags (ctx, n_gpu_layers, mmproj, max_pixels)
├── data/
│   ├── raw/                           # รูปเอกสารต้นฉบับ (gitignore หากติด PDPA/ข้อมูลจริง)
│   │   └── manifest.jsonl             # {doc_id, image_path, doc_type, template_id, source, dpi}
│   ├── splits/                        # ผลจาก template-based split (commit ลง git ได้)
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   ├── test.jsonl
│   │   └── split_audit.json           # รายงานตรวจ leakage และ balance
│   ├── distilled/                     # Output จาก 30B Teacher
│   │   ├── teacher_raw.jsonl          # ผลดิบทั้งหมด (รวมตัวที่ถูก reject เพื่อทำ error analysis)
│   │   ├── teacher_filtered.jsonl     # ผ่าน Rejection Sampling แล้ว พร้อมเทรน
│   │   └── rejection_stats.json       # สัดส่วนที่ตกแต่ละกฎ (ใช้เขียนใน Report)
│   └── scripts/
│       ├── make_splits.py             # Group-stratified split by template_id
│       ├── run_teacher_distill.py     # Async batch inference ไปยัง 30B Teacher
│       └── filter_distilled.py        # Rejection sampling & schema validation
├── train/
│   ├── dataset.py                     # Collator สำหรับ Qwen3-VL (dynamic resolution / max_pixels)
│   ├── train_qlora.py                 # QLoRA training script (PEFT + bitsandbytes / Unsloth)
│   ├── merge_lora.py                  # Merge LoRA adapter กลับเข้า Base BF16/FP16
│   └── export_gguf.sh                 # แปลง HF model → GGUF (F16 → Q4_K_M) + mmproj.gguf
├── eval/
│   ├── normalizer.py                  # กติกา Normalize ภาษาไทย / ตัวเลข / วันที่
│   ├── metrics.py                     # Field-level F1, Strict JSON Validity, Line-item matching
│   ├── bench_llamacpp.py              # วัด TTFT, Tokens/s, Peak VRAM (pynvml) บน RTX 5060
│   ├── run_eval.py                    # End-to-end evaluation pipeline (Zero-shot vs Student vs Teacher)
│   └── results/                       # เก็บ predictions.jsonl และ summary.json ของแต่ละ run
├── report/
│   ├── technical_report.tex           # LaTeX (2-column IEEE/arXiv style, 3-5 หน้า)
│   ├── figures/                       # กราฟ F1 vs VRAM, Error breakdown, Latency distribution
│   └── tables/                        # ตาราง benchmark auto-generated จาก eval/results/
└── tests/
    ├── test_normalizer.py             # Unit tests กติกาภาษาไทย/วันที่ พ.ศ.-ค.ศ./ตัวเลข
    ├── test_schema.py                 # ตรวจ JSON Schema validation
    └── test_split_leakage.py          # Assert ว่าไม่มี template_id ซ้ำข้าม split
```

---

## 2. Strict JSON Schema & Normalization Rules

### 2.1 Unified Strict JSON Schema (`configs/schema.json`)

ใช้ Schema กลางชุดเดียวรองรับทั้ง 3 ประเภทเอกสาร (`tax_invoice`, `receipt`, `delivery_note`) โดยบังคับให้ทุก key ต้องมีอยู่เสมอ (`null` หากไม่มีในเอกสาร) และห้ามมี key เกิน (`additionalProperties: false`):

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "doc_type",
    "doc_number",
    "issue_date",
    "seller_name",
    "seller_tax_id",
    "buyer_name",
    "buyer_tax_id",
    "currency",
    "subtotal",
    "vat_amount",
    "grand_total",
    "line_items"
  ],
  "properties": {
    "doc_type": { "type": "string", "enum": ["tax_invoice", "receipt", "delivery_note"] },
    "doc_number": { "type": ["string", "null"] },
    "issue_date": { "type": ["string", "null"], "pattern": "^\\d{4}-\\d{2}-\\d{2}$" },
    "seller_name": { "type": ["string", "null"] },
    "seller_tax_id": { "type": ["string", "null"], "pattern": "^\\d{13}$" },
    "buyer_name": { "type": ["string", "null"] },
    "buyer_tax_id": { "type": ["string", "null"], "pattern": "^\\d{13}$" },
    "currency": { "type": "string", "enum": ["THB", "USD", "EUR", "OTHER"] },
    "subtotal": { "type": ["number", "null"] },
    "vat_amount": { "type": ["number", "null"] },
    "grand_total": { "type": ["number", "null"] },
    "line_items": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["description", "quantity", "unit_price", "amount"],
        "properties": {
          "description": { "type": "string" },
          "quantity": { "type": ["number", "null"] },
          "unit_price": { "type": ["number", "null"] },
          "amount": { "type": ["number", "null"] }
        }
      }
    }
  }
}
```

### 2.2 Normalization Rules (ก่อนคิด Field-level F1)

ต้องรัน Deterministic Normalizer (`eval/normalizer.py`) กับทั้ง **Prediction** และ **Ground Truth** ก่อนเปรียบเทียบ:

1. **Unicode & Thai Script Normalization:**
   - แปลงเป็น `NFC` (`unicodedata.normalize("NFC", text)`) เพื่อรวมสระอำ (`\u0e4d\u0e32` → `\u0e33`)
   - ลบ Zero-width characters (`\u200b`, `\u200c`, `\u200d`, `\ufeff`) และ soft hyphen
   - จัดลำดับสระ/วรรณยุกต์ที่พิมพ์สลับ (เช่น `pythainlp.util.normalize`) เพื่อแก้ปัญหาสระลอย/วรรณยุกต์ซ้อน
   - แปลงเลขไทย `๐-๙` → เลขอารบิก `0-9`
   - ยุบ whitespace หลายตัวเป็นช่องว่างเดียว และ `.strip()`
2. **Company / Entity Name (`seller_name`, `buyer_name`):**
   - Normalize คำนำหน้า/ลงท้ายมาตรฐานให้เป็นรูปเดียวกัน เช่น `บจก.` / `บ.จ.ก.` → `บริษัท ... จำกัด`, `บมจ.` → `บริษัท ... จำกัด (มหาชน)`, `หจก.` → `ห้างหุ้นส่วนจำกัด`
   - ลบวงเล็บสาขาที่ไม่จำเป็นออกจากชื่อหลัก หรือแยก normalize คำว่า `(สำนักงานใหญ่)` ให้เป็นรูปแบบมาตรฐานเดียว
3. **Tax ID (`seller_tax_id`, `buyer_tax_id`):**
   - ลบขีด `-`, ช่องว่าง และตัวอักษรที่ไม่ใช่ตัวเลขทั้งหมด → คงเหลือเฉพาะ 13 หลัก (`^\d{13}$`)
4. **Dates (`issue_date`):**
   - แปลงทุกรูปแบบ (`15/03/2569`, `15 มี.ค. 69`, `15 มีนาคม 2569`, `2026-03-15`) เป็น **ISO-8601 ค.ศ. (`YYYY-MM-DD`)**
   - กติกาปี พ.ศ. → ค.ศ.: หากปี ≥ 2400 ให้ลบ `543`; หากปี 2 หลัก (`65`–`99`) และบริบทเป็นภาษาไทยให้แปลงเป็น `2500 + yy - 543`
5. **Numbers & Currency (`subtotal`, `vat_amount`, `grand_total`, `quantity`, `unit_price`, `amount`):**
   - ลบคอมม่า `,`, สัญลักษณ์ `฿`, `บาท`, `THB`
   - แปลงเป็น `Decimal` แล้วปัดทศนิยม 2 ตำแหน่ง (`ROUND_HALF_UP`) สำหรับจำนวนเงิน
   - ใช้ความคลาดเคลื่อน `±0.01` เมื่อเทียบ float ใน F1 เพื่อกัน floating-point rounding artifact
6. **Empty / Missing Values:**
   - แปลง `""`, `"-"`, `"N/A"`, `"ไม่มี"`, `"null"` → Python `None`

---

## 3. Template-Based Split Strategy (กัน Data Leakage)

### 3.1 หลักการแบ่ง (Group-Stratified Split)
เอกสารธุรกิจภาษาไทยมักมีเลย์เอาต์ซ้ำกันต่อบริษัท (Template) หากสุ่มแบ่งระดับหน้า (Page-level random split) โมเดลจะจำตำแหน่งพิกเซลของเทมเพลตได้ (Data Leakage) ทำให้ค่า F1 สูงเกินจริง

- **หน่วยการแบ่ง (Split Unit):** `template_id` (ห้ามมี `template_id` เดียวกันอยู่ข้าม Train / Val / Test เด็ดขาด)
- **สัดส่วนแนะนำ (ตัวอย่าง 30 เทมเพลต / 600 หน้า):**
  - **Train:** 70% ของเทมเพลต (21 เทมเพลต ≈ 420 หน้า)
  - **Val:** 15% ของเทมเพลต (4–5 เทมเพลต ≈ 90 หน้า) — ใช้เลือก checkpoint & early stopping
  - **Test (Unseen Templates):** 15% ของเทมเพลต (4–5 เทมเพลต ≈ 90 หน้า) — ล็อกไว้ห้ามแตะจนกว่าจะวัดผลสุดท้าย
- **Stratification:** แบ่งแบบ `StratifiedGroupKFold` หรือ greedy bin-packing โดยคุมให้ทุก split มีสัดส่วนของ `doc_type` (`tax_invoice`, `receipt`, `delivery_note`) ใกล้เคียงกัน

### 3.2 วิธีเช็กความสมดุล (`data/splits/split_audit.json`)
สคริปต์ `make_splits.py` ต้องรัน assertion อัตโนมัติ 4 ข้อ:
1. **Zero Template Overlap:** `len(train_templates & val_templates) == 0` และ `len(train_templates & test_templates) == 0`
2. **Zero Image Hash Duplicate:** เช็ก perceptual hash (`pHash`) กันรูปซ้ำ/สแกนซ้ำข้าม split
3. **Class Balance Drift:** สัดส่วนของแต่ละ `doc_type` ใน Train/Val/Test ต้องต่างกันไม่เกิน `±5%`
4. **Complexity Balance:** ค่าเฉลี่ยจำนวน `line_items` ต่อหน้า และสัดส่วนเอกสารที่เป็นภาพถ่าย/สแกนเอียง (noisy) ใน Val/Test ต้องใกล้เคียง Train

---

## 4. Distillation Pipeline & Filtering

### 4.1 Prompt สำหรับ 30B Teacher (`Muse Glimmer 1.5`)

**System Prompt:**
```text
You are a precise Thai financial document extraction engine.
Your task is to read the provided Thai document image and extract structured fields strictly following the target JSON schema.

Output format MUST contain exactly two blocks:
1. <think>...</think>: Briefly verify document type, tax IDs (13 digits), Buddhist Era (พ.ศ.) to Christian Era (ค.ศ., subtract 543) date conversion, and arithmetic consistency (subtotal + vat_amount == grand_total, sum of line_items == subtotal).
2. <json>...</json>: A single valid JSON object matching the schema. Use null for missing fields. Do not include markdown fences inside <json>.
```

**User Prompt:**
```text
Extract all fields from this Thai document image into the required JSON schema.
Rules:
- Convert all dates to YYYY-MM-DD (Christian Era / ค.ศ.).
- Strip dashes/spaces from 13-digit Tax IDs.
- Output numbers as pure floats/integers without commas or currency symbols.
- Keep Thai text exact; do not translate descriptions.
Schema keys: doc_type, doc_number, issue_date, seller_name, seller_tax_id, buyer_name, buyer_tax_id, currency, subtotal, vat_amount, grand_total, line_items[{description, quantity, unit_price, amount}].
```

### 4.2 กฎ Rejection Sampling (`data/scripts/filter_distilled.py`)
คัดกรอง output ของ 30B Teacher ก่อนนำไปเทรน Student เพื่อไม่ให้ Student จำ hallucination:

1. **Structural Gate:** ต้อง parse `<think>` และ `<json>` ได้ และ `<json>` ต้องผ่าน `jsonschema.validate()` 100%
2. **Arithmetic Consistency Gate:**
   - หากมี `subtotal`, `vat_amount`, `grand_total`: ตรวจ `abs((subtotal + vat_amount) - grand_total) <= 0.05`
   - หากมี `line_items`: ตรวจ `abs(sum(item.amount) - subtotal) <= 0.05` (หรือเทียบกับ `grand_total` กรณี VAT-inclusive)
   - สำหรับแต่ละแถว: ตรวจ `abs((quantity * unit_price) - amount) <= 0.05` (หากมีส่วนลดให้ log warning)
3. **Domain Format Gate:**
   - `seller_tax_id` / `buyer_tax_id` (ถ้าไม่ null) ต้องมี 13 หลักพอดี และผ่านสูตร Check Digit เลขประจำตัวผู้เสียภาษีไทย
   - `issue_date` ต้องอยู่ในช่วงปีสมเหตุสมผล (`2015-01-01` ถึงปีปัจจุบัน) — ดักเคส Teacher ลืมลบ 543 (เช่นได้ปี `2569`)
4. **Best-of-N Retry:** หาก sample ใดตกเกณฑ์ ให้ retry Teacher สูงสุด `N=2` ครั้ง (temperature `0.2` → `0.4`) ถ้ายังตกให้ทิ้ง (drop) และบันทึกเหตุผลลง `rejection_stats.json`

> **หมายเหตุสำคัญสำหรับ Student Training:** ตอนเทรน Student ให้ตัดสินใจชัดเจนว่าจะเทรนแบบ **CoT + JSON** (ช้ากว่าตอน inference แต่แม่นยำกว่า) หรือ **Direct JSON** (TTFT/Total latency เร็วกว่ามากบน 8 GB VRAM) — แนะนำให้เทรนทั้ง 2 แบบเป็น Ablation study ใน Technical Report!

---

## 5. QLoRA & Quantization Config (สำหรับ 8 GB VRAM)

### 5.1 QLoRA Training Hyperparameters (`configs/qlora_qwen3vl_4b.yaml`)
*(หมายเหตุ: การเทรน QLoRA แนะนำรันบน GPU 16–24 GB เช่น RTX 4090 / Colab L4 / A10G เพื่อให้ batch size และ resolution ไม่ถูกบีบจนเกินไป ส่วน Inference รันจริงบน RTX 5060 8 GB)*

| Parameter | Qwen3-VL-4B (Primary) | Qwen3-VL-8B (Ablation) | เหตุผล |
| :--- | :--- | :--- | :--- |
| **Quantization (Train)** | 4-bit NF4 + Double Quant (`bf16` compute) | 4-bit NF4 + Double Quant (`bf16` compute) | ลด VRAM ตอนเทรนโดยไม่เสียความแม่นยำ |
| **LoRA Rank (`r`) / Alpha** | `r=16`, `alpha=32` | `r=16`, `alpha=32` | สมดุลสำหรับ dataset 400–600 หน้า กัน overfitting |
| **LoRA Target Modules** | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` | เหมือนกัน | ครอบคลุมทั้ง Attention และ MLP ของ LLM backbone |
| **Vision Encoder / Merger** | Freeze Vision Encoder, **Train Merger/Projector** | Freeze Vision Encoder, **Train Merger/Projector** | ปรับ alignment ตัวอักษรไทยโดยไม่ทำลาย visual features |
| **Learning Rate** | `2e-4` (Cosine, warmup 5%) | `1e-4` (Cosine, warmup 5%) | เสถียรสำหรับ QLoRA |
| **Epochs / Batch Size** | `3` epochs, effective BS = `16` (micro=2, grad_accum=8) | `3` epochs, effective BS = `16` (micro=1, grad_accum=16) | ป้องกันการจำ template เกินพอดี |
| **Max Seq Length** | `4096` tokens | `4096` tokens | รองรับ vision tokens + line items จำนวนมาก |
| **Image `min_pixels` / `max_pixels`** | `256*28*28` / `1024*28*28` (~800K px) | `256*28*28` / `768*28*28` (~600K px) | **สำคัญมาก:** อ่านสระ/วรรณยุกต์ไทยชัด แต่ไม่ระเบิด KV cache |

### 5.2 GGUF Conversion & RTX 5060 (8 GB VRAM) Budget

ขั้นตอนใน `train/export_gguf.sh`:
1. Merge LoRA adapter เข้า Base model (BF16) ด้วย `merge_lora.py`
2. แปลง LLM backbone เป็น GGUF F16 → Quantize เป็น `Q4_K_M` ด้วย `llama-quantize`
3. แปลง Vision Projector เป็น `mmproj-model-f16.gguf` (หรือ `Q8_0` — **ห้าม quantize mmproj ต่ำกว่า Q8_0** เพราะจะทำให้ตัวอักษรไทยเบลอ/เพี้ยน)

**VRAM Budget บน RTX 5060 (8.0 GB):**
- `Qwen3-VL-4B (Q4_K_M)`: Weights ~2.6 GB + `mmproj` (F16) ~0.8 GB + KV Cache (`ctx=4096`, Q8_0 KV) ~0.6 GB + Compute Buffer ~0.8 GB = **Peak ~4.8 GB** (ปลอดภัยมาก เหลือ headroom > 3 GB)
- `Qwen3-VL-8B (Q4_K_M)`: Weights ~5.0 GB + `mmproj` (F16) ~0.9 GB + KV Cache (`ctx=4096`, Q8_0 KV) ~0.9 GB + Compute Buffer ~0.9 GB = **Peak ~7.7 GB** (ปริ่ม 8 GB — ต้องเปิด `-ctk q8_0 -ctv q8_0` และคุม `max_pixels` เข้มงวด มิฉะนั้นจะ OOM หรือ offload ลง RAM ทำให้ TTFT พุ่ง)

---

## 6. Evaluation Script Design & Benchmark Table Template

### 6.1 โครงสร้างสคริปต์วัดผลอัตโนมัติ (`eval/run_eval.py`)

```text
Test Split (test.jsonl)
   │
   ▼
[1. Inference Runner (bench_llamacpp.py)]
   - รันผ่าน llama-server (OpenAI-compatible API + GBNF/JSON grammar toggle)
   - บันทึก: raw_output, ttft_ms (stream first token), total_ms, peak_vram_gb (pynvml polling thread 50ms)
   │
   ▼
[2. Parser & Schema Validator]
   - แยก <json> block → json.loads() → jsonschema.validate()
   - คำนวณ Strict JSON Validity (%)
   │
   ▼
[3. Thai Normalizer (normalizer.py)]
   - NFC + เลขไทย→อารบิก + พ.ศ.→ค.ศ. + Tax ID 13 หลัก + Decimal(2dp)
   │
   ▼
[4. Field-level Scorer (metrics.py)]
   - Header Fields: Exact Match หลัง Normalize → Precision / Recall / Micro-F1 / Macro-F1
   - Line Items: Hungarian Matching (optimal bipartite matching) ด้วย similarity ของ (description, amount) เพื่อไม่ให้ลำดับแถวสลับแล้วได้ 0
   │
   ▼
[5. Report Generator]
   - บันทึก eval/results/<run_name>/summary.json + error_cases.jsonl + Markdown/LaTeX table
```

### 6.2 Benchmark Table Template (สำหรับ README & Technical Report)

| Model | Params / Quant | Mode | Field-level Micro-F1 (%) ↑ | Line-Item F1 (%) ↑ | Strict JSON Validity (%) ↑ | Median TTFT (ms) ↓ | Peak VRAM (GB) ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Muse Glimmer 1.5** *(Teacher)* | 30B (API / BF16) | CoT + JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(Zero-shot)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(SiamDoc Distilled)* | 4B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **Qwen3-VL-4B** *(SiamDoc Distilled)* | 4B / Q4_K_M | CoT + JSON | — | — | — | — | — |
| **Qwen3-VL-8B** *(Zero-shot)* | 8B / Q4_K_M | Direct JSON | — | — | — | — | — |
| **Qwen3-VL-8B** *(SiamDoc Distilled)* | 8B / Q4_K_M | Direct JSON | — | — | — | — | — |

---

## 7. จุดเสี่ยงสำคัญ (Pitfalls) ในเอกสารภาษาไทย & การรัน VLM บน 8 GB VRAM

### ด้านเอกสารภาษาไทย (Thai Document Pitfalls)
1. **สระและวรรณยุกต์ขนาดเล็กหายเมื่อย่อภาพ:** ฟอนต์ใบกำกับภาษีไทย (เช่น Angsana, Browallia, TH Sarabun) มีไม้เอก/ไม้โท/สระอิ ขนาดเล็กมาก หากตั้ง `max_pixels` ต่ำกว่า ~500K px โมเดลจะอ่าน `บ้าน` เป็น `บาน` หรือเลข `6`/`8`/`9` สลับกัน
2. **ปี พ.ศ. vs ค.ศ. และปี 2 หลัก:** ใบเสร็จไทยมักเขียน `15/03/69` ซึ่งโมเดล VLM ทั่วไปมักตีความเป็น `1969` หรือ `2069` แทนที่จะเป็น `2026` (2569 - 543) ต้องย้ำใน Teacher Prompt + บังคับตรวจใน Rejection Sampling
3. **ตารางแบบไม่มีเส้นแบ่ง (Borderless Tables) & Multi-line Descriptions:** รายการสินค้าภาษาไทยมักตัดคำขึ้นบรรทัดใหม่โดยไม่เว้นวรรค ทำให้โมเดลแยก 1 รายการออกเป็น 2 `line_items` — แก้ด้วยการใช้ Hungarian Matching ตอนวัดผล และให้ Teacher ตรวจยอดรวม (`sum(amount) == subtotal`) ใน `<think>`
4. **ตราประทับ / ลายเซ็นทับตัวเลข (Stamp & Signature Occlusion):** ใบกำกับภาษี/ใบส่งของจริงมักมีตราปั๊ม "จ่ายแล้ว / รับของแล้ว" ทับยอดรวมหรือวันที่ ควรเก็บสัดส่วนเอกสารที่มี noise ไว้ใน Test set และรายงาน Error Breakdown แยกใน Report

### ด้านการรัน VLM บน 8 GB VRAM (RTX 5060 Pitfalls)
1. **Vision Tokens ระเบิด KV Cache:** รูปสแกน A4 ที่ 300 DPI (2480×3508 px) ถ้าไม่ cap `max_pixels` จะกิน token มากกว่า 4,000–6,000 tokens ทำให้ OOM ทันทีบน 8 GB VRAM ต้องคุม `max_pixels` ให้สม่ำเสมอทั้งตอน Train และ Inference
2. **Quantize `mmproj` ต่ำเกินไป:** การ quantize vision projector ลงไป 4-bit ทำให้ความแม่นยำการอ่านตัวเลขไทยตกฮวบ ให้คง `mmproj` ไว้ที่ `F16` หรือ `Q8_0` เสมอ
3. **Silent CPU Offloading ใน `llama.cpp`:** หาก VRAM ไม่พอสำหรับ `Qwen3-VL-8B` แล้ว `llama.cpp` แอบ offload บาง layer ไป CPU ค่า TTFT จะพุ่งจากหลักร้อย ms เป็นหลายวินาที ต้องบังคับ `-ngl 99` และวัด Peak VRAM ผ่าน `pynvml` ควบคู่เสมอ
4. **JSON Grammar (`GBNF`) vs Distillation Quality:** หากเปิด Constrained Decoding (JSON Schema grammar) ใน `llama.cpp` ค่า Strict JSON Validity จะเป็น 100% เสมอ แต่บางครั้งอาจบังคับให้โมเดล generate token ผิดความหมาย — ใน Technical Report ควรรายงานทั้ง **Unconstrained Validity** (วัดความสามารถจริงของโมเดลหลัง Distillation) และ **Constrained (Production)** แยกกัน
