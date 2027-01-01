PYTHON ?= python

.PHONY: help push-hub test lint

help:
	@echo "SiamDoc: push-hub | test | lint"

push-hub:
	$(PYTHON) scripts/push_hub.py --folder $(RELEASE_DIR) --repo-id $(HF_REPO_ID) --artifact-type $(ARTIFACT_TYPE)

test:
	$(PYTHON) -m pytest

lint:
	ruff check src scripts tests notebooks/*.ipynb --select E,F,W,I,B,UP,SIM
