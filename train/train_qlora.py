"""QLoRA fine-tuning entrypoint for Qwen3-VL-4B / 8B (SiamDoc distillation)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from train.dataset import SiamDocVLDataset, make_qwen3vl_collator


def _configure_vision_modules(model: Any, freeze_vision: bool, train_merger: bool) -> None:
    """Freeze vision encoder while optionally keeping the merger/projector trainable."""
    for name, param in model.named_parameters():
        lower = name.lower()
        is_merger = "merger" in lower or "multi_modal_projector" in lower
        is_visual = "visual" in lower or "vision_tower" in lower
        if is_merger:
            param.requires_grad = train_merger
        elif is_visual and freeze_vision:
            param.requires_grad = False


def train(config_path: Path) -> None:
    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
        try:
            from transformers import AutoModelForImageTextToText as VLModelClass
        except ImportError:
            from transformers import AutoModelForVision2Seq as VLModelClass
    except ImportError as exc:
        raise SystemExit(
            f"Missing training dependency ({exc}). Install with: pip install -e \".[train]\""
        ) from exc

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    img_cfg = cfg["image"]
    data_cfg = cfg["data"]
    tr_cfg = cfg["training"]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(model_cfg["load_in_4bit"]),
        bnb_4bit_quant_type=model_cfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=bool(model_cfg["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=getattr(torch, model_cfg["bnb_4bit_compute_dtype"]),
    )

    processor = AutoProcessor.from_pretrained(
        model_cfg["base_model"],
        min_pixels=int(img_cfg["min_pixels"]),
        max_pixels=int(img_cfg["max_pixels"]),
    )
    model = VLModelClass.from_pretrained(
        model_cfg["base_model"],
        quantization_config=bnb_config,
        torch_dtype=getattr(torch, model_cfg["torch_dtype"]),
        attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
        device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        bias=lora_cfg.get("bias", "none"),
        target_modules=list(lora_cfg["target_modules"]),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    _configure_vision_modules(
        model,
        freeze_vision=bool(lora_cfg.get("freeze_vision_encoder", True)),
        train_merger=bool(lora_cfg.get("train_merger_projector", True)),
    )
    model.print_trainable_parameters()

    train_ds = SiamDocVLDataset(Path(data_cfg["train_file"]), mode=data_cfg["mode"])
    eval_path = Path(data_cfg["val_file"])
    eval_ds = SiamDocVLDataset(eval_path, mode=data_cfg["mode"]) if eval_path.exists() else None
    collator = make_qwen3vl_collator(processor, max_seq_length=int(data_cfg["max_seq_length"]))

    training_args = TrainingArguments(
        output_dir=tr_cfg["output_dir"],
        num_train_epochs=float(tr_cfg["num_train_epochs"]),
        per_device_train_batch_size=int(tr_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(tr_cfg["gradient_accumulation_steps"]),
        per_device_eval_batch_size=int(tr_cfg.get("per_device_eval_batch_size", 1)),
        learning_rate=float(tr_cfg["learning_rate"]),
        lr_scheduler_type=tr_cfg["lr_scheduler_type"],
        warmup_ratio=float(tr_cfg["warmup_ratio"]),
        weight_decay=float(tr_cfg["weight_decay"]),
        max_grad_norm=float(tr_cfg["max_grad_norm"]),
        bf16=bool(tr_cfg["bf16"]),
        gradient_checkpointing=bool(tr_cfg["gradient_checkpointing"]),
        logging_steps=int(tr_cfg["logging_steps"]),
        eval_strategy=tr_cfg["eval_strategy"] if eval_ds is not None else "no",
        save_strategy=tr_cfg["save_strategy"],
        save_total_limit=int(tr_cfg["save_total_limit"]),
        seed=int(tr_cfg["seed"]),
        report_to=tr_cfg.get("report_to", "none"),
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
    )
    trainer.train()
    model.save_pretrained(tr_cfg["output_dir"])
    processor.save_pretrained(tr_cfg["output_dir"])
    print(f"Saved QLoRA adapter and processor to {tr_cfg['output_dir']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen3-VL QLoRA student for SiamDoc.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
