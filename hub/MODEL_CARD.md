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
  - handwriting-recognition
  - vlm
  - pruning
  - qwen3_5
---

# __REPO_ID__

Compact Thai handwriting recognition model fine-tuned (and optionally pruned) from `__BASE_MODEL__` (`Apache-2.0`) on [`iapp/thai_handwriting_dataset`](https://huggingface.co/datasets/iapp/thai_handwriting_dataset) (`Apache-2.0`).

- **Code & Notebooks:** [github.com/chisanucha-plum/siamdocs](https://github.com/chisanucha-plum/siamdocs)
- **Target Hardware:** Single Colab L4 for training; consumer GPUs (e.g., RTX 5060 8 GB) for offline inference

## Usage

```python
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

repo_id = "__REPO_ID__"
processor = AutoProcessor.from_pretrained(repo_id)
model = AutoModelForImageTextToText.from_pretrained(repo_id, dtype="auto", device_map="auto")

image = Image.open("line.jpg").convert("RGB")
longest_side = max(image.size)
if longest_side < 1600:
    scale_factor = 1600 / longest_side
    image = image.resize(
        (round(image.width * scale_factor), round(image.height * scale_factor)),
        Image.LANCZOS,
    )

prompt = "ถอดข้อความลายมือในภาพให้ตรงตามที่เขียนทุกตัวอักษร ห้ามแก้คำสะกดผิด ตอบเฉพาะข้อความ"
messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    enable_thinking=False,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)
output_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(processor.decode(output_ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Benchmark Results (`iApp val`, 100 lines)

| Model | Params | Exact Match ↑ | Mean CER (%) ↓ | Median CER (%) ↓ | Median Latency (ms) ↓ | Peak VRAM (GB) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | `0.85B` | `0.00%` | `96.75` | `51.61` | `1,069.1` | `2.328` |
| `ovisocr3_th_085b` *(Phase 2A)* | `0.85B` | `43.00%` | `7.50` | `1.87` | `855.6` | `5.110`\* |
| `__REPO_ID__` | — | — | — | — | — | — |

*\*Measured immediately after training; fresh-load inference uses `~2.33 GB`.*

## Limitations & Privacy (PDPA)

- Current Phase 2A checkpoint was trained on single handwritten lines from `iapp/thai_handwriting_dataset` (1 epoch); cursive short phrases (`BEST 2019`: `20.99%` Mean CER) lag behind long natural sentences (`Wang`: `4.12%` Mean CER).
- Real-world full-page school worksheets require line cropping and unseen evaluation. Always verify output before grading or official record-keeping.
- No raw student photos or personal identifiers are included in this release.
