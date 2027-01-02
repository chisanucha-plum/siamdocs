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

SiamDoc adapts `__BASE_MODEL__` (Apache-2.0) for Thai handwriting recognition on [`iapp/thai_handwriting_dataset`](https://huggingface.co/datasets/iapp/thai_handwriting_dataset) (Apache-2.0).

Source notebooks and release scripts live at [github.com/chisanucha-plum/siamdocs](https://github.com/chisanucha-plum/siamdocs). Training and evaluation ran on one NVIDIA L4 GPU.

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

## Benchmark results

### `iApp` validation (`n=100`, NVIDIA L4)

| Model | Params | Exact (%) | Mean CER (%) | Median (%) | Latency (ms) | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | 853M | 0.00 | 96.75 | 51.61 | 1,069.1 | 2.33 |
| `ovisocr3_th_085b` (2A) | 853M | 43.00 | 7.50 | 1.87 | 855.6 | 5.11* |
| `ovisocr3_th_085b_v2` (2A-v2) | 853M | 43.00 | 9.41 | 2.80 | 850.5 | 2.55 |
| `ovisocr3_th_vocab45k` (2C, 0-step) | 645M | 44.00 | 8.07 | 2.46 | 794.8 | 3.16 |
| `ovisocr3_th_16l_vocab45k` (2B) | 479M | 39.00 | 7.52 | 2.13 | 554.5 | 1.26 |

*Measured right after training. Standalone inference uses about 2.33 GB.

### Unseen `ThaiOCRBench` handwritten (`n=209`, CC BY-SA 4.0)

| Model | Params | Exact (%) | Capped CER (%) | Median (%) | CJK leaks | Latency (ms) | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ovisocr3_base` | 853M | 0.48 | 84.09 | 91.30 | 4 | 1,200.5 | 5.15 |
| `ovisocr3_th_085b` (2A) | 853M | 1.44 | 65.42 | 78.48 | 0 | 694.6 | 3.56 |
| `ovisocr3_th_085b_v2` (2A-v2) | 853M | 2.87 | 62.06 | 71.43 | 1 | 690.2 | 3.56 |
| `ovisocr3_th_vocab45k` (2C, 0-step) | 645M | 2.87 | 62.41 | 75.00 | 0 | 701.2 | 3.15 |
| `ovisocr3_th_16l_vocab45k` (2B) | 479M | 0.00 | 84.34 | 90.62 | 0 | 444.4 | 1.26 |

## Limitations and privacy

- All checkpoints are trained on single handwritten lines from `iapp/thai_handwriting_dataset`. Full pages need a line detector before inference.
- `ovisocr3_th_16l_vocab45k` (479M) is fast on in-domain lines but overfits to `iApp` vocabulary on `ThaiOCRBench`. Use `ovisocr3_th_vocab45k` (645M) for unseen layouts.
- Verify OCR output before grading or official record-keeping.
- This release contains no raw student photos or personal identifiers.
