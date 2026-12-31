"""Merge QLoRA adapter into base model and optionally export GGUF Q4_K_M + mmproj.

Ref: https://github.com/ggml-org/llama.cpp (2-pass VLM conversion: LLM + --mmproj)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def merge_adapter(
    base_model: str, adapter_dir: Path, out_dir: Path, dtype: str = "bfloat16"
) -> None:
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise SystemExit(f'Missing dep ({exc}). Install: pip install -e ".[train]"') from exc

    base = AutoModelForImageTextToText.from_pretrained(
        base_model, torch_dtype=getattr(torch, dtype), device_map="cpu"
    )
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)
    AutoProcessor.from_pretrained(str(adapter_dir)).save_pretrained(out_dir)
    print(f"Merged model -> {out_dir}")


def export_gguf(
    merged_dir: Path, out_dir: Path, llama_cpp_dir: Path, quant: str = "Q4_K_M", mmproj: str = "f16"
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    quant_bin = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    f16_path = out_dir / "siamdoc-llm-f16.gguf"
    q_path = out_dir / f"siamdoc-llm-{quant}.gguf"
    mm_path = out_dir / f"mmproj-model-{mmproj}.gguf"

    subprocess.run(
        [
            sys.executable,
            str(converter),
            str(merged_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ],
        check=True,
    )
    subprocess.run([str(quant_bin), str(f16_path), str(q_path), quant], check=True)
    subprocess.run(
        [
            sys.executable,
            str(converter),
            str(merged_dir),
            "--mmproj",
            "--outfile",
            str(mm_path),
            "--outtype",
            mmproj,
        ],
        check=True,
    )
    print(f"Exported GGUF -> {q_path} | {mm_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Merge LoRA adapter and optionally export GGUF.")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--merged-out", type=Path, required=True)
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16"))
    p.add_argument("--gguf-out", type=Path, default=None)
    p.add_argument("--llama-cpp-dir", type=Path, default=None)
    p.add_argument("--quant", default="Q4_K_M")
    p.add_argument("--mmproj", default="f16", help="Keep f16 or q8_0 for Thai diacritics/digits")
    a = p.parse_args()

    merge_adapter(a.base, a.adapter, a.merged_out, dtype=a.dtype)
    if a.gguf_out and a.llama_cpp_dir:
        export_gguf(a.merged_out, a.gguf_out, a.llama_cpp_dir, quant=a.quant, mmproj=a.mmproj)


if __name__ == "__main__":
    main()
