"""QLoRA fine-tuning entrypoint for Qwen3-VL-4B / 8B (SiamDoc distillation)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from train.dataset import SiamDocVLDataset, make_qwen3vl_collator


def _configure_vision_modules(model: Any, freeze_vision: bool, train_merger: bool) -> None:
    for name, param in model.named_parameters():
        low = name.lower()
        if "merger" in low or "multi_modal_projector" in low:
            param.requires_grad = train_merger
        elif freeze_vision and ("visual" in low or "vision_tower" in low):
            param.requires_grad = False


def train(config_path: Path) -> None:
    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            f'Missing training dependency ({exc}). Install: pip install -e ".[train]"'
        ) from exc

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    m, l_cfg, img, d, tr = cfg["model"], cfg["lora"], cfg["image"], cfg["data"], cfg["training"]

    processor = AutoProcessor.from_pretrained(
        m["base_model"], min_pixels=int(img["min_pixels"]), max_pixels=int(img["max_pixels"])
    )
    model = AutoModelForImageTextToText.from_pretrained(
        m["base_model"],
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=bool(m["load_in_4bit"]),
            bnb_4bit_quant_type=m["bnb_4bit_quant_type"],
            bnb_4bit_use_double_quant=bool(m["bnb_4bit_use_double_quant"]),
            bnb_4bit_compute_dtype=getattr(torch, m["bnb_4bit_compute_dtype"]),
        ),
        torch_dtype=getattr(torch, m["torch_dtype"]),
        attn_implementation=m.get("attn_implementation", "sdpa"),
        device_map="auto",
    )
    model.config.use_cache = False
    model = get_peft_model(
        prepare_model_for_kbit_training(model),
        LoraConfig(
            r=int(l_cfg["r"]),
            lora_alpha=int(l_cfg["lora_alpha"]),
            lora_dropout=float(l_cfg["lora_dropout"]),
            bias=l_cfg.get("bias", "none"),
            target_modules=list(l_cfg["target_modules"]),
            task_type="CAUSAL_LM",
        ),
    )
    _configure_vision_modules(
        model,
        bool(l_cfg.get("freeze_vision_encoder", True)),
        bool(l_cfg.get("train_merger_projector", True)),
    )
    model.print_trainable_parameters()

    train_ds = SiamDocVLDataset(Path(d["train_file"]), mode=d["mode"])
    eval_ds = (
        SiamDocVLDataset(Path(d["val_file"]), mode=d["mode"])
        if Path(d["val_file"]).exists()
        else None
    )
    args = TrainingArguments(
        **{k: v for k, v in tr.items() if k != "eval_strategy"},
        eval_strategy=tr["eval_strategy"] if eval_ds else "no",
        remove_unused_columns=False,
    )
    Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=make_qwen3vl_collator(processor, int(d["max_seq_length"])),
    ).train()
    model.save_pretrained(tr["output_dir"])
    processor.save_pretrained(tr["output_dir"])
    print(f"Saved adapter & processor -> {tr['output_dir']}")


def main() -> None:
    p = argparse.ArgumentParser(description="Train Qwen3-VL QLoRA student.")
    p.add_argument("--config", type=Path, required=True)
    train(p.parse_args().config)


if __name__ == "__main__":
    main()
