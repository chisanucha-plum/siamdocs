"""Merge QLoRA adapter into base model and optionally export GGUF Q4_K_M + mmproj.

Ref: https://github.com/ggml-org/llama.cpp (2-pass VLM conversion: LLM + --mmproj)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path


def merge_adapter(
    base_model: str, adapter_dir: Path, output_dir: Path, dtype: str = "bfloat16"
) -> None:
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise SystemExit(f'Missing dependency ({exc}). Install: pip install -e ".[train]"') from exc

    base = AutoModelForImageTextToText.from_pretrained(
        base_model, torch_dtype=getattr(torch, dtype), device_map="cpu"
    )
    merged_model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    output_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    AutoProcessor.from_pretrained(str(adapter_dir)).save_pretrained(output_dir)
    print(f"Merged model saved to {output_dir}")


def export_gguf(
    merged_dir: Path,
    output_dir: Path,
    llama_cpp_dir: Path,
    quant: str = "Q4_K_M",
    mmproj_type: str = "f16",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    converter_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    quantize_binary = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    quantized_path = output_dir / f"siamdoc-llm-{quant}.gguf"
    mmproj_path = output_dir / f"mmproj-model-{mmproj_type}.gguf"

    # Write intermediate ~8 GB f16 GGUF to local temp storage instead of Google Drive FUSE.
    with tempfile.TemporaryDirectory() as temp_dir:
        fp16_path = Path(temp_dir) / "siamdoc-llm-f16.gguf"
        subprocess.run(
            [
                sys.executable,
                str(converter_script),
                str(merged_dir),
                "--outfile",
                str(fp16_path),
                "--outtype",
                "f16",
            ],
            check=True,
        )
        subprocess.run(
            [str(quantize_binary), str(fp16_path), str(quantized_path), quant], check=True
        )

    subprocess.run(
        [
            sys.executable,
            str(converter_script),
            str(merged_dir),
            "--mmproj",
            "--outfile",
            str(mmproj_path),
            "--outtype",
            mmproj_type,
        ],
        check=True,
    )
    print(f"Exported GGUF files: {quantized_path} | {mmproj_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter and optionally export GGUF.")
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--merged-out", type=Path, required=True)
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16"))
    parser.add_argument("--gguf-out", type=Path, default=None)
    parser.add_argument("--llama-cpp-dir", type=Path, default=None)
    parser.add_argument("--quant", default="Q4_K_M")
    parser.add_argument(
        "--mmproj", default="f16", help="Keep f16 or q8_0 for Thai diacritics/digits"
    )
    parser.add_argument(
        "--skip-merge", action="store_true", help="Reuse existing --merged-out directory"
    )
    args = parser.parse_args()

    if not args.skip_merge:
        merge_adapter(args.base, args.adapter, args.merged_out, dtype=args.dtype)
    if args.gguf_out and args.llama_cpp_dir:
        export_gguf(
            args.merged_out,
            args.gguf_out,
            args.llama_cpp_dir,
            quant=args.quant,
            mmproj_type=args.mmproj,
        )


if __name__ == "__main__":
    main()
