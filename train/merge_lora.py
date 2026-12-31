"""Merge trained QLoRA adapter into base Qwen3-VL weights prior to GGUF export."""

from __future__ import annotations

import argparse
from pathlib import Path


def merge_adapter(
    base_model: str, adapter_dir: Path, out_dir: Path, dtype: str = "bfloat16"
) -> None:
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise SystemExit(
            f'Missing merge dependency ({exc}). Install: pip install -e ".[train]"'
        ) from exc

    base = AutoModelForImageTextToText.from_pretrained(
        base_model, torch_dtype=getattr(torch, dtype), device_map="cpu"
    )
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)
    AutoProcessor.from_pretrained(str(adapter_dir)).save_pretrained(out_dir)
    print(f"Merged model saved -> {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="Merge LoRA adapter into base Qwen3-VL.")
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16"))
    a = p.parse_args()
    merge_adapter(a.base, a.adapter, a.out, dtype=a.dtype)


if __name__ == "__main__":
    main()
