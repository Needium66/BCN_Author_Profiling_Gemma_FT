import argparse
import json
from pathlib import Path
import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def build_prompt(row: dict, target_attrs: list[str]) -> str:
    attrs_str = ", ".join(target_attrs)
    conv = row.get("conversation", row.get("text", ""))
    target = json.dumps({k: row[k] for k in target_attrs if k in row}, ensure_ascii=False)
    return (
        f"<start_of_turn>user\n"
        f"Predict speaker attributes ({attrs_str}) as strict JSON for this utterance:\n{conv}\n"
        f"<end_of_turn>\n<start_of_turn>model\n{target}<end_of_turn>"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to run spec JSON")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    hp = cfg["hyperparameters"]
    strategy = cfg["strategy"].lower()
    model_id = cfg["model_id"]
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"torch_dtype": torch.bfloat16}
    quant_cfg = None
    peft_cfg = None

    if strategy == "qlora":
        q = hp["quantization"]
        compute_dtype = getattr(torch, q.get("compute_dtype", "bfloat16"))
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=q.get("load_in_4bit", True),
            bnb_4bit_quant_type=q.get("type", "nf4"),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=q.get("double_quant", True),
        )
        model_kwargs["quantization_config"] = quant_cfg

    if strategy in {"lora", "qlora"}:
        lcfg = hp["lora"]
        peft_cfg = LoraConfig(
            r=lcfg["r"],
            lora_alpha=lcfg["alpha"],
            lora_dropout=lcfg["dropout"],
            target_modules=lcfg["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if strategy == "qlora":
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=train_cfg.get("gradient_checkpointing", True)
        )

    raw_ds = load_dataset("json", data_files={"train": data_cfg["train_file"]})["train"]
    if data_cfg.get("shuffle_seed") is not None:
        raw_ds = raw_ds.shuffle(seed=data_cfg["shuffle_seed"])

    target_attrs = data_cfg.get("target_attributes", ["age", "gender"])
    formatted_ds = raw_ds.map(
        lambda r: {"text": build_prompt(r, target_attrs)},
        remove_columns=raw_ds.column_names,
    )

    sft_args = SFTConfig(
        output_dir=str(out_dir),
        dataset_text_field="text",
        max_length=train_cfg.get("max_seq_length", 512),
        num_train_epochs=train_cfg.get("num_train_epochs", 1),
        per_device_train_batch_size=train_cfg.get("per_device_train_batch_size", 4),
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 8),
        learning_rate=hp["learning_rate"],
        optim=hp.get("optimizer", "adamw_torch"),
        bf16=train_cfg.get("precision", "bfloat16") == "bfloat16",
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
        logging_steps=train_cfg.get("logging_steps", 50),
        save_strategy=train_cfg.get("save_strategy", "epoch"),
        save_total_limit=train_cfg.get("save_total_limit", 1),
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=formatted_ds,
        peft_config=peft_cfg,
        args=sft_args,
    )
    train_result = trainer.train()
    trainer.model.save_pretrained(str(out_dir / "final_model"))
    tokenizer.save_pretrained(str(out_dir / "final_model"))

    (out_dir / "train_metrics.json").write_text(
        json.dumps({"run_id": cfg["id"], "strategy": strategy, "metrics": train_result.metrics}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()