"""Merge trained QLoRA adapter back into full-precision base model before GGUF conversion."""

from __future__ import annotations

import argparse
from pathlib import Path


def merge_adapter(base_model: str, adapter_dir: Path, out_dir: Path, dtype: str = "bfloat16") -> None:
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as VLModelClass
        except ImportError:
            from transformers import AutoModelForVision2Seq as VLModelClass
    except ImportError as exc:
        raise SystemExit(
            f"Missing merge dependency ({exc}). Install with: pip install -e \".[train]\""
        ) from exc

    base = VLModelClass.from_pretrained(
        base_model,
        torch_dtype=getattr(torch, dtype),
        device_map="cpu",
    )
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)
    AutoProcessor.from_pretrained(str(adapter_dir)).save_pretrained(out_dir)
    print(f"Merged model saved to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base Qwen3-VL model.")
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16"))
    args = parser.parse_args()
    merge_adapter(args.base, args.adapter, args.out, dtype=args.dtype)


if __name__ == "__main__":
    main()
