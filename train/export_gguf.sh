#!/usr/bin/env bash
set -euo pipefail
# Ref: https://github.com/ggml-org/llama.cpp (2-pass VLM conversion: LLM + --mmproj)

MERGED_DIR="${1:?Usage: export_gguf.sh <MERGED_DIR> <OUT_DIR> <LLAMA_CPP_DIR>}"
OUT_DIR="${2:?Usage: export_gguf.sh <MERGED_DIR> <OUT_DIR> <LLAMA_CPP_DIR>}"
LLAMA_CPP_DIR="${3:?Usage: export_gguf.sh <MERGED_DIR> <OUT_DIR> <LLAMA_CPP_DIR>}"
QUANT="${QUANT:-Q4_K_M}"
MMPROJ_TYPE="${MMPROJ_TYPE:-f16}" # Keep >= q8_0 to preserve Thai diacritics/digits

mkdir -p "${OUT_DIR}"
F16="${OUT_DIR}/siamdoc-llm-f16.gguf"
QGGUF="${OUT_DIR}/siamdoc-llm-${QUANT}.gguf"
MMPROJ="${OUT_DIR}/mmproj-model-${MMPROJ_TYPE}.gguf"

python "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${MERGED_DIR}" --outfile "${F16}" --outtype f16
"${LLAMA_CPP_DIR}/build/bin/llama-quantize" "${F16}" "${QGGUF}" "${QUANT}"
python "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${MERGED_DIR}" --mmproj --outfile "${MMPROJ}" --outtype "${MMPROJ_TYPE}"

echo "Exported: ${QGGUF} | ${MMPROJ}"
