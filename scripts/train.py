"""QLoRA fine-tuning CLI for Qwen3-VL-4B / 8B (single- or multi-task)."""

from __future__ import annotations

import argparse
import inspect
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from siamdoc.dataset import SiamDocDataset, make_collator


def _configure_vision_modules(model: Any, freeze_vision: bool, train_merger: bool) -> None:
    for param_name, param in model.named_parameters():
        lower_name = param_name.lower()
        if "lora_" in lower_name:
            continue
        is_merger = "merger" in lower_name or "multi_modal_projector" in lower_name
        is_vision = "visual" in lower_name or "vision_tower" in lower_name
        if is_merger:
            # 4-bit bitsandbytes weights are uint8 and cannot require gradients.
            if not param.is_floating_point():
                continue
            param.requires_grad = train_merger
        elif freeze_vision and is_vision:
            param.requires_grad = False


def _upcast_trainable_params_to_fp32(model: Any) -> None:
    # PyTorch fp16 GradScaler refuses to unscale fp16 gradients; master weights must be fp32.
    import torch

    for param in model.parameters():
        if param.requires_grad and param.is_floating_point() and param.dtype != torch.float32:
            param.data = param.data.float()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen3-VL QLoRA student.")
    parser.add_argument("--config", type=Path, required=True)
    config_path = parser.parse_args().config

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
        raise SystemExit(f'Missing dependency ({exc}). Install: pip install -e ".[train]"') from exc

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg = config["model"]
    lora_cfg = config["lora"]
    image_cfg = config["image"]
    data_cfg = config["data"]
    training_cfg = config["training"]

    processor = AutoProcessor.from_pretrained(
        model_cfg["base_model"],
        min_pixels=int(image_cfg["min_pixels"]),
        max_pixels=int(image_cfg["max_pixels"]),
    )
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=bool(model_cfg["load_in_4bit"]),
        bnb_4bit_quant_type=model_cfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=bool(model_cfg["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=getattr(torch, model_cfg["bnb_4bit_compute_dtype"]),
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_cfg["base_model"],
        quantization_config=quantization_config,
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
    if not training_cfg.get("bf16"):
        _upcast_trainable_params_to_fp32(model)
    trainable_dtypes = Counter(
        str(param.dtype) for param in model.parameters() if param.requires_grad
    )
    print(f"Trainable parameter dtypes: {dict(trainable_dtypes)}")
    model.print_trainable_parameters()

    train_dataset = SiamDocDataset(Path(data_cfg["train_file"]), mode=data_cfg["mode"])
    val_path = Path(data_cfg["val_file"])
    eval_dataset = SiamDocDataset(val_path, mode=data_cfg["mode"]) if val_path.exists() else None

    trainer_kwargs = {key: value for key, value in training_cfg.items() if key != "eval_strategy"}
    use_manual_fp16_autocast = bool(trainer_kwargs.get("fp16")) and not bool(
        trainer_kwargs.get("bf16")
    )
    # On T4 (no bf16), disable Trainer GradScaler to avoid fp16 unscale errors with QLoRA + vision,
    # while running forward/eval inside fp16 autocast so vision and LoRA dtypes stay aligned.
    if use_manual_fp16_autocast:
        trainer_kwargs["fp16"] = False
        print("Using fp16 autocast without GradScaler; trainable weights stay fp32.")
    # Transformers 5.x removed warmup_ratio; warmup_steps accepts float ratios directly.
    supported_args = inspect.signature(TrainingArguments.__init__).parameters
    if "warmup_ratio" in trainer_kwargs and "warmup_ratio" not in supported_args:
        trainer_kwargs["warmup_steps"] = trainer_kwargs.pop("warmup_ratio")
    eval_strategy = training_cfg["eval_strategy"] if eval_dataset is not None else "no"
    training_args = TrainingArguments(
        **trainer_kwargs,
        eval_strategy=eval_strategy,
        remove_unused_columns=False,
    )

    if use_manual_fp16_autocast:

        class _FP16AutocastTrainer(Trainer):
            def compute_loss(
                self, model: Any, inputs: Any, return_outputs: bool = False, **kwargs: Any
            ) -> Any:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    return super().compute_loss(
                        model, inputs, return_outputs=return_outputs, **kwargs
                    )

            def prediction_step(
                self,
                model: Any,
                inputs: Any,
                prediction_loss_only: bool,
                ignore_keys: Any = None,
            ) -> Any:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    return super().prediction_step(
                        model,
                        inputs,
                        prediction_loss_only=prediction_loss_only,
                        ignore_keys=ignore_keys,
                    )

        trainer_class: type[Trainer] = _FP16AutocastTrainer
    else:
        trainer_class = Trainer

    trainer = trainer_class(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=make_collator(processor, int(data_cfg["max_seq_length"])),
    )
    trainer.train()

    output_dir = training_cfg["output_dir"]
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    print(f"Saved adapter and processor to {output_dir}")


if __name__ == "__main__":
    main()
