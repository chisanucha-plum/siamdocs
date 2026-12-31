PYTHON ?= python
MANIFEST ?= data/raw/manifest.jsonl
RUN_NAME ?= qwen3vl_4b

.PHONY: help split distill distill-code filter filter-code train-4b train-8b export eval eval-code push-hub test lint

help:
	@echo "SiamDoc: split | distill | distill-code | filter | filter-code | train-4b | train-8b | export | eval | eval-code | push-hub | test | lint"

split:
	$(PYTHON) scripts/split.py --manifest $(MANIFEST) --out-dir data/splits

distill:
	$(PYTHON) scripts/distill.py --task thai_doc --config configs/distill_doc.yaml --split data/splits/train.jsonl --out data/distilled/doc_raw.jsonl

distill-code:
	$(PYTHON) scripts/distill.py --task code_grade --config configs/distill_code_grade.yaml --split data/splits/code_train.jsonl --out data/distilled/code_raw.jsonl

filter:
	$(PYTHON) scripts/filter.py --task thai_doc --input data/distilled/doc_raw.jsonl --out data/distilled/doc_filtered.jsonl --stats data/distilled/doc_stats.json

filter-code:
	$(PYTHON) scripts/filter.py --task code_grade --input data/distilled/code_raw.jsonl --out data/distilled/code_filtered.jsonl --stats data/distilled/code_stats.json

train-4b:
	$(PYTHON) scripts/train.py --config configs/qlora_4b.yaml

train-8b:
	$(PYTHON) scripts/train.py --config configs/qlora_8b.yaml

export:
	$(PYTHON) scripts/export.py --base $(BASE_MODEL) --adapter $(ADAPTER_DIR) --merged-out $(MERGED_DIR) --gguf-out $(GGUF_DIR) --llama-cpp-dir $(LLAMA_CPP_DIR)

eval:
	$(PYTHON) scripts/eval.py --task thai_doc --split data/splits/test.jsonl --out-dir outputs/eval/$(RUN_NAME)_doc

eval-code:
	$(PYTHON) scripts/eval.py --task code_grade --split data/splits/code_test.jsonl --out-dir outputs/eval/$(RUN_NAME)_code

push-hub:
	$(PYTHON) scripts/push_hub.py --folder $(RELEASE_DIR) --repo-id $(HF_REPO_ID) --artifact-type $(ARTIFACT_TYPE)

test:
	$(PYTHON) -m pytest

lint:
	ruff check src scripts tests --select E,F,W,I,B,UP,SIM
