#!/usr/bin/env bash
set -euo pipefail

# Convert a merged Qwen3-VL HF directory into:
#   1) LLM backbone GGUF: F16 -> Q4_K_M
#   2) Vision projector GGUF: mmproj-model-f16.gguf (keep >= Q8_0 to preserve Thai diacritics)

MERGED_DIR="${1:?Usage: export_gguf.sh <MERGED_DIR> <OUT_DIR> <LLAMA_CPP_DIR>}"
OUT_DIR="${2:?Usage: export_gguf.sh <MERGED_DIR> <OUT_DIR> <LLAMA_CPP_DIR>}"
LLAMA_CPP_DIR="${3:?Usage: export_gguf.sh <MERGED_DIR> <OUT_DIR> <LLAMA_CPP_DIR>}"
QUANT="${QUANT:-Q4_K_M}"
MMPROJ_TYPE="${MMPROJ_TYPE:-f16}"

mkdir -p "${OUT_DIR}"

F16_GGUF="${OUT_DIR}/siamdoc-llm-f16.gguf"
QUANT_GGUF="${OUT_DIR}/siamdoc-llm-${QUANT}.gguf"
MMPROJ_GGUF="${OUT_DIR}/mmproj-model-${MMPROJ_TYPE}.gguf"

echo "[1/3] Converting LLM backbone to GGUF (f16)..."
python "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${MERGED_DIR}" \
  --outfile "${F16_GGUF}" \
  --outtype f16

echo "[2/3] Quantizing LLM backbone to ${QUANT}..."
"${LLAMA_CPP_DIR}/build/bin/llama-quantize" "${F16_GGUF}" "${QUANT_GGUF}" "${QUANT}"

echo "[3/3] Converting vision projector (mmproj) to ${MMPROJ_TYPE} (do NOT go below Q8_0)..."
python "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${MERGED_DIR}" \
  --mmproj \
  --outfile "${MMPROJ_GGUF}" \
  --outtype "${MMPROJ_TYPE}"

echo "Done:"
echo "  LLM:    ${QUANT_GGUF}"
echo "  MMPROJ: ${MMPROJ_GGUF}"
