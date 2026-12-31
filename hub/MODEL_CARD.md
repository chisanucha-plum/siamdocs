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

Dual-task Thai Vision-Language model distilled from **Muse Glimmer 1.5 (30B)** into `__BASE_MODEL__` using QLoRA and rejection sampling:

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

## Benchmark Results (Template)

| Model | Params / Quant | Mode | Micro-F1 (%) ↑ | Line-Item F1 (%) ↑ | Strict JSON (%) ↑ | Median TTFT (ms) ↓ | Peak VRAM (GB) ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Muse Glimmer 1.5 (Teacher) | 30B (API / BF16) | CoT + JSON | — | — | — | — | — |
| __BASE_MODEL__ (Zero-shot) | Q4_K_M | Direct JSON | — | — | — | — | — |
| __REPO_ID__ | Q4_K_M | Direct JSON | — | — | — | — | — |

## Limitations & Privacy (PDPA)

- Trained and evaluated on template-disjoint splits; unseen handwritten forms, severe stamp occlusion, or heavily blurred photos may reduce accuracy.
- Always verify arithmetic totals (`subtotal + vat_amount == grand_total`) and 13-digit Thai Tax ID checksums in production.
- No raw personal/customer documents are included in this release.
