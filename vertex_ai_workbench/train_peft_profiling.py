from pathlib import Path
import argparse
import inspect
import json
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

SYSTEM_PROMPT = (
    "You are a forensic linguist performing author profiling on British English "
    "transcripts. Analyze the conversation excerpt and output ONLY valid JSON "
    'with keys "age" and "gender".'
)


def format_example(example):
    target_obj = {
        "age": example.get("age"),
        "gender": example.get("gender"),
    }
    text = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Conversation:\n{example['conversation']}\n\n"
        f"JSON:\n{json.dumps(target_obj, ensure_ascii=False)}"
    )
    return {"formatted_text": text}


def get_text_target_modules(
    model,
    suffixes=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
):
    """Collect full module names only on the language decoder, excluding audio/vision towers."""
    targets = []
    skip_tokens = ("vision", "audio", "mm_", "multimodal", "embed_vision", "embed_audio")
    for name, mod in model.named_modules():
        lower_name = name.lower()
        if any(tok in lower_name for tok in skip_tokens):
            continue
        if mod.__class__.__name__ == "Gemma4ClippableLinear":
            continue
        if name.endswith(suffixes):
            targets.append(name)
    return targets


def build_sft_config(args):
    bf16_ok = torch.cuda.is_bf16_supported()
    kwargs = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        bf16=bf16_ok,
        fp16=not bf16_ok,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if args.mode == "qlora" else "adamw_torch",
        logging_steps=5,
        save_strategy="steps",
        save_steps=250,
        save_total_limit=2,
        dataset_text_field="formatted_text",
        report_to="none",
    )
    sig = inspect.signature(SFTConfig.__init__).parameters
    if "max_length" in sig:
        kwargs["max_length"] = args.max_seq_len
    elif "max_seq_length" in sig:
        kwargs["max_seq_length"] = args.max_seq_len

    filtered_kwargs = {k: v for k, v in kwargs.items() if k in sig}
    return SFTConfig(**filtered_kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["qlora", "lora"], required=True)
    parser.add_argument("--model-id", default="google/gemma-4-E4B")
    parser.add_argument(
        "--data-file",
        default="/content/bnc_profiling/data/train_split.jsonl",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--resume-from-checkpoint", default=None, help="Checkpoint path or 'auto'")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_kwargs = {
        "dtype": compute_dtype,
        "device_map": "auto",
    }

    if args.mode == "qlora":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(args.model_id, **model_kwargs)
    model.config.use_cache = False
    model.enable_input_require_grads()

    target_modules = get_text_target_modules(model)
    print(f"Found {len(target_modules)} text-decoder target modules.")
    if not target_modules:
        raise RuntimeError("No text-decoder target modules found; inspect model.named_modules().")

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    raw_ds = load_dataset("json", data_files=args.data_file, split="train")
    if args.max_rows is not None:
        raw_ds = raw_ds.select(range(min(args.max_rows, len(raw_ds))))

    train_ds = raw_ds.map(
        format_example,
        remove_columns=raw_ds.column_names,
        num_proc=2,
    )

    sft_config = build_sft_config(args)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        args=sft_config,
    )

    resume_ckpt = args.resume_from_checkpoint
    if resume_ckpt == "auto":
        ckpts = sorted(
            Path(args.output_dir).glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        resume_ckpt = str(ckpts[-1]) if ckpts else None
        if resume_ckpt:
            print(f"Auto-resuming from latest checkpoint: {resume_ckpt}")

    trainer.train(resume_from_checkpoint=resume_ckpt)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Completed {args.mode.upper()} training -> {args.output_dir}")


if __name__ == "__main__":
    main()
