---
license: apache-2.0
language:
  - th
  - en
base_model: __BASE_MODEL__
pipeline_tag: image-text-to-text
library_name: transformers
tags:
  - thai
  - ocr
  - document-extraction
  - structured-output
  - vlm
  - knowledge-distillation
  - qlora
  - gguf
  - llama-cpp
---

# __REPO_ID__

Thai Vision-Language model fine-tuned from `__BASE_MODEL__` using QLoRA for structured output. Current GGUF release is a **`thai_doc` `direct_json` baseline** trained on 500 validated samples from [`botnick/Netra-Thai-Accounting-Synth`](https://huggingface.co/datasets/botnick/Netra-Thai-Accounting-Synth) (`CC BY-SA 4.0`); CoT distillation from **Muse Glimmer 1.5 (30B)** and `code_grade` weights are planned:

1. **`thai_doc`:** Thai financial document extraction (tax invoice, receipt, delivery note → strict JSON).
2. **`code_grade`:** Student coding assignment grading from IDE/terminal screenshots and source code / PDF text (rubric scoring + Thai feedback).

- **Code & Blueprint:** [github.com/chisanucha-plum/siamdocs](https://github.com/chisanucha-plum/siamdocs)
- **Target Inference Hardware:** NVIDIA RTX 5060 (8 GB VRAM) via `llama.cpp` (`Q4_K_M` LLM + `F16`/`Q8_0` `mmproj`)

## Usage

### Transformers

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

repo_id = "__REPO_ID__"
processor = AutoProcessor.from_pretrained(repo_id, min_pixels=200704, max_pixels=802816)
model = AutoModelForImageTextToText.from_pretrained(repo_id, dtype=torch.bfloat16, device_map="auto")

image = Image.open("invoice.png").convert("RGB")
messages = [
    {"role": "system", "content": [{"type": "text", "text": "Return ONLY valid JSON matching the SiamDoc schema."}]},
    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Extract all fields from this Thai document image into JSON."}]},
]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=1024)
print(processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0])
```

### llama.cpp (GGUF Q4_K_M, 8 GB VRAM)

```bash
llama-server \
  -m siamdoc-llm-Q4_K_M.gguf \
  --mmproj mmproj-model-f16.gguf \
  --jinja -c 4096 -ngl -1 -ctk q8_0 -ctv q8_0
```

> Keep `mmproj` at `f16` or `q8_0`. Quantizing `mmproj` below `q8_0` degrades Thai diacritics and digits.

## Benchmark Results

Measured via `llama.cpp` (`-c 4096 -ngl -1 --flash-attn on -ctk q8_0 -ctv q8_0`) on **NVIDIA L4 (22 GB)** using 60 held-out synthetic docs (`Netra` `validation` split). Target **RTX 5060 (8 GB)** numbers and **Muse Glimmer 1.5 (30B)** CoT runs are pending.

| Model | Params / Quant | Mode | Micro-F1 (%) ↑ | Line-Item F1 (%) ↑ | Strict JSON (%) ↑ | Median TTFT (ms) ↓ | Peak VRAM (GB) ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Muse Glimmer 1.5 (Teacher) | 30B (API / BF16) | CoT + JSON | — | — | — | — | — |
| __BASE_MODEL__ (Zero-shot)\* | Q4_K_M | Direct JSON | 8.04 | 0.00 | 0.00 | 1147.9 | 4.81 |
| __REPO_ID__ (Unconstrained) | Q4_K_M | Direct JSON | **83.29** | **98.16** | **96.67** | **1105.1** | **4.81** |
| __REPO_ID__ (GBNF Schema) | Q4_K_M | Direct JSON | **83.29** | **98.16** | **96.67** | 1121.0 | **4.81** |

\*Header Macro-F1: `7.77%` (Zero-shot) vs `84.58%` (SiamDoc); median total latency: `13.60 s` vs `5.47 s` / `5.51 s`. Zero-shot `0.00%` reflects schema-key mismatch (`invoice_no`, `vendor_name`, Thai `doc_type`), not complete OCR blindness (`Zero-shot + GBNF` pending). SiamDoc's 2 remaining errors (`58/60`) are 10-digit phone numbers mapped to `buyer_tax_id`; `llama.cpp` JSON-Schema-to-GBNF did not enforce `^\d{13}$`.

Per-field F1 (SiamDoc): `doc_number` `100.0%`, `currency` `100.0%`, `subtotal`/`grand_total` `98.3%`, `buyer_tax_id` `96.8%`, `vat_amount` `96.7%`, `doc_type` `95.0%`, `seller_tax_id` `88.7%` (11 `null` misses), `issue_date` `66.7%`, `seller_name` `53.3%`, `buyer_name` `36.7%`.

## Limitations & Privacy (PDPA)

- Current baseline was trained/evaluated on synthetic Netra `train`/`validation` splits (`500`/`60` docs), **not** yet on real scanned/mobile photos or custom template-disjoint splits; rare Thai names, small diacritics (`seller_name` / `buyer_name`), and `issue_date` day/month accuracy remain weak points at `max_pixels=802816`.
- Always verify arithmetic totals (`subtotal + vat_amount == grand_total`) and 13-digit Thai Tax ID checksums (and reject 10-digit phone numbers) in production.
- No raw personal/customer documents are included in this release.
