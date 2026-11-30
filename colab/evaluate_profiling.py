import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from datasets import load_dataset
from peft import PeftModel
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SYSTEM_PROMPT = (
    "You are a forensic linguist performing author profiling on British English "
    "transcripts. Analyze the conversation excerpt and output ONLY valid JSON "
    'with keys "age" and "gender".'
)


def build_eval_prompt(conversation: str) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Conversation:\n{conversation}\n\n"
        "JSON:\n"
    )


def normalize_label(val: Optional[object]) -> str:
    if val is None:
        return ""
    return re.sub(r"\s+", " ", str(val).strip())


def parse_prediction_json(raw_text: str) -> Tuple[Optional[Dict], bool]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj, True
    except Exception:
        pass

    match = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj, True
        except Exception:
            pass

    return None, False


def load_model_for_eval(
    model_id: str,
    adapter_dir: Optional[str],
    load_4bit: bool,
    dtype: torch.dtype,
):
    model_kwargs = {
        "dtype": dtype,
        "device_map": "auto",
    }
    if load_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model


def compute_metrics(records: List[Dict]) -> Dict:
    total = len(records)
    json_valid_count = sum(1 for r in records if r["json_valid"])

    y_age_true = [r["true_age"] for r in records]
    y_age_pred = [r["pred_age"] for r in records]

    y_gen_true = [r["true_gender"] for r in records]
    y_gen_pred = [r["pred_gender"] for r in records]

    joint_correct = sum(
        1
        for r in records
        if r["true_age"] != ""
        and r["true_gender"] != ""
        and r["pred_age"] == r["true_age"]
        and r["pred_gender"] == r["true_gender"]
    )

    return {
        "num_examples": total,
        "json_valid_rate": json_valid_count / total if total else 0.0,
        "joint_exact_match_accuracy": joint_correct / total if total else 0.0,
        "age": {
            "accuracy": accuracy_score(y_age_true, y_age_pred) if total else 0.0,
            "macro_f1": f1_score(y_age_true, y_age_pred, average="macro", zero_division=0) if total else 0.0,
        },
        "gender": {
            "accuracy": accuracy_score(y_gen_true, y_gen_pred) if total else 0.0,
            "macro_f1": f1_score(y_gen_true, y_gen_pred, average="macro", zero_division=0) if total else 0.0,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate forensic author profiling model.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--test-file", default="/content/bnc_profiling/data/test_data.jsonl")
    parser.add_argument("--output-dir", default="/content/bnc_profiling/eval_results")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-input-len", type=int, default=256)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tokenizer_source = (
        args.adapter_dir
        if (args.adapter_dir and Path(args.adapter_dir, "tokenizer_config.json").exists())
        else args.model_id
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = load_model_for_eval(
        model_id=args.model_id,
        adapter_dir=args.adapter_dir,
        load_4bit=args.load_4bit,
        dtype=dtype,
    )

    ds = load_dataset("json", data_files=args.test_file, split="train")
    if args.max_samples is not None:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    total_rows = len(ds)
    records: List[Dict] = []
    device = next(model.parameters()).device
    start_time = time.time()
    next_log_threshold = args.log_every

    for start_idx in range(0, total_rows, args.batch_size):
        batch_rows = ds[start_idx : start_idx + args.batch_size]
        conversations = batch_rows.get("conversation", [])
        ages = batch_rows.get("age", [None] * len(conversations))
        genders = batch_rows.get("gender", [None] * len(conversations))

        prompts = [build_eval_prompt(c or "") for c in conversations]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_input_len,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        padded_prompt_len = input_ids.shape[1]

        with torch.inference_mode():
            gen_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for offset in range(len(prompts)):
            raw_completion = tokenizer.decode(
                gen_ids[offset][padded_prompt_len:],
                skip_special_tokens=True,
            )
            parsed_obj, is_valid = parse_prediction_json(raw_completion)
            true_age = normalize_label(ages[offset])
            true_gender = normalize_label(genders[offset])

            records.append(
                {
                    "index": start_idx + offset,
                    "true_age": true_age,
                    "true_gender": true_gender,
                    "pred_age": normalize_label(parsed_obj.get("age")) if parsed_obj else "",
                    "pred_gender": normalize_label(parsed_obj.get("gender")) if parsed_obj else "",
                    "json_valid": is_valid,
                    "raw_completion": raw_completion,
                }
            )

        done_count = len(records)
        if args.log_every > 0 and (done_count >= next_log_threshold or done_count == total_rows):
            elapsed = time.time() - start_time
            rate = done_count / elapsed if elapsed > 0 else 0.0
            print(
                f"[{args.run_name}] {done_count}/{total_rows} rows evaluated "
                f"({elapsed:.1f}s elapsed, {rate:.1f} rows/s)",
                flush=True,
            )
            while next_log_threshold <= done_count:
                next_log_threshold += args.log_every

    summary = compute_metrics(records)
    summary.update(
        {
            "run_name": args.run_name,
            "model_id": args.model_id,
            "adapter_dir": args.adapter_dir,
            "test_file": args.test_file,
            "batch_size": args.batch_size,
            "elapsed_seconds": round(time.time() - start_time, 2),
        }
    )

    metrics_path = Path(args.output_dir) / f"{args.run_name}_metrics.json"
    preds_path = Path(args.output_dir) / f"{args.run_name}_predictions.jsonl"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(preds_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(json.dumps(summary, indent=2))
    print(f"Saved metrics -> {metrics_path}")
    print(f"Saved predictions -> {preds_path}")


if __name__ == "__main__":
    main()
