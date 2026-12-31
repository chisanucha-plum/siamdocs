PYTHON ?= python
MANIFEST ?= data/raw/manifest.jsonl
TEACHER_CFG ?= configs/distill_teacher.yaml
SCHEMA ?= configs/schema.json

.PHONY: help split distill filter train-4b train-8b merge export-gguf push-hub eval test

help:
	@echo "SiamDoc Makefile targets:"
	@echo "  make split        - Run template-based group-stratified split + audit"
	@echo "  make distill      - Run 30B teacher distillation on train split"
	@echo "  make filter       - Apply rejection sampling & schema/arithmetic gates"
	@echo "  make train-4b     - QLoRA fine-tune Qwen3-VL-4B (primary 8 GB target)"
	@echo "  make train-8b     - QLoRA fine-tune Qwen3-VL-8B (ablation)"
	@echo "  make merge        - Merge LoRA adapter back into base model"
	@echo "  make export-gguf  - Convert merged HF model to GGUF Q4_K_M + mmproj F16"
	@echo "  make push-hub     - Validate & upload adapter/merged/gguf to Hugging Face Hub"
	@echo "  make eval         - Evaluate predictions against test split"
	@echo "  make test         - Run unit test suite (pytest)"

split:
	$(PYTHON) data/scripts/make_splits.py --manifest $(MANIFEST) --out-dir data/splits

distill:
	$(PYTHON) data/scripts/run_teacher_distill.py --config $(TEACHER_CFG) --split data/splits/train.jsonl --out data/distilled/teacher_raw.jsonl

filter:
	$(PYTHON) data/scripts/filter_distilled.py --input data/distilled/teacher_raw.jsonl --schema $(SCHEMA) --out data/distilled/teacher_filtered.jsonl --stats data/distilled/rejection_stats.json

filter-code:
	$(PYTHON) data/scripts/filter_code_grade.py --input data/distilled/code_grade_raw.jsonl --schema configs/schema_code_grade.json --out data/distilled/code_grade_filtered.jsonl --stats data/distilled/code_grade_rejection_stats.json

train-4b:
	$(PYTHON) train/train_qlora.py --config configs/qlora_qwen3vl_4b.yaml

train-8b:
	$(PYTHON) train/train_qlora.py --config configs/qlora_qwen3vl_8b.yaml

merge:
	$(PYTHON) train/merge_lora.py --base $(BASE_MODEL) --adapter $(ADAPTER_DIR) --out $(MERGED_DIR)

export-gguf:
	bash train/export_gguf.sh $(MERGED_DIR) $(OUT_DIR) $(LLAMA_CPP_DIR)

push-hub:
	$(PYTHON) train/push_to_hub.py --folder $(RELEASE_DIR) --repo-id $(HF_REPO_ID) --artifact-type $(ARTIFACT_TYPE)

eval:
	$(PYTHON) eval/run_eval.py --config configs/llamacpp_rtx5060.yaml --split data/splits/test.jsonl --schema $(SCHEMA) --out-dir eval/results/$(RUN_NAME)

test:
	$(PYTHON) -m pytest
