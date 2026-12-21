import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def parse_json_prediction(text: str) -> tuple[dict | None, bool]:
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if not match:
        return None, False
    try:
        obj = json.loads(match.group(0))
        if isinstance(obj, dict) and "age" in obj and "gender" in obj:
            return obj, True
        return None, False
    except json.JSONDecodeError:
        return None, False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    strategy = cfg["strategy"].lower()
    base_model_id = cfg["model_id"]
    eval_file = cfg["data"]["eval_file"]
    batch_size = cfg.get("eval", {}).get("batch_size", 32)
    max_new_tokens = cfg.get("eval", {}).get("max_new_tokens", 64)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if strategy == "qlora":
        q = cfg["hyperparameters"]["quantization"]
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=q.get("type", "nf4"),
            bnb_4bit_compute_dtype=getattr(torch, q.get("compute_dtype", "bfloat16")),
            bnb_4bit_use_double_quant=q.get("double_quant", True),
        )
        base = AutoModelForCausalLM.from_pretrained(base_model_id, quantization_config=bnb, device_map="auto")
        model = PeftModel.from_pretrained(base, args.model_dir)
    elif strategy == "lora":
        base = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.bfloat16, device_map="auto")
        model = PeftModel.from_pretrained(base, args.model_dir)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16, device_map="auto")

    model.eval()
    rows = [json.loads(line) for line in Path(eval_file).read_text(encoding="utf-8").splitlines() if line.strip()]

    age_labels = sorted({str(r["age"]) for r in rows})
    age_to_idx = {label: i for i, label in enumerate(age_labels)}
    gender_labels = sorted({str(r["gender"]) for r in rows})

    y_true_age, y_pred_age = [], []
    y_true_gen, y_pred_gen = [], []
    valid_json_count = 0

    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        prompts = [
            f"<start_of_turn>user\nPredict speaker attributes (age, gender) as strict JSON:\n"
            f"{r.get('conversation', r.get('text', ''))}\n<end_of_turn>\n<start_of_turn>model\n"
            for r in batch
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        completions = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)

        for r, comp in zip(batch, completions):
            parsed, ok = parse_json_prediction(comp)
            if ok:
                valid_json_count += 1
            pred_age = str(parsed["age"]) if ok else "__INVALID__"
            pred_gen = str(parsed["gender"]) if ok else "__INVALID__"
            y_true_age.append(str(r["age"]))
            y_pred_age.append(pred_age)
            y_true_gen.append(str(r["gender"]))
            y_pred_gen.append(pred_gen)

    # Adjacent +-1 cohort accuracy
    adj_hits = []
    for t, p in zip(y_true_age, y_pred_age):
        if p in age_to_idx:
            adj_hits.append(int(abs(age_to_idx[t] - age_to_idx[p]) <= 1))
        else:
            adj_hits.append(0)

    age_cm = confusion_matrix(y_true_age, y_pred_age, labels=age_labels + ["__INVALID__"])
    gen_cm = confusion_matrix(y_true_gen, y_pred_gen, labels=gender_labels + ["__INVALID__"])

    pd.DataFrame(age_cm, index=age_labels + ["__INVALID__"], columns=age_labels + ["__INVALID__"]).to_csv(
        out_dir / "age_confusion_matrix.csv"
    )
    pd.DataFrame(gen_cm, index=gender_labels + ["__INVALID__"], columns=gender_labels + ["__INVALID__"]).to_csv(
        out_dir / "gender_confusion_matrix.csv"
    )

    report = {
        "run_id": cfg["id"],
        "n_samples": len(rows),
        "json_validity_pct": round(100.0 * valid_json_count / max(len(rows), 1), 4),
        "age_exact_accuracy_pct": round(100.0 * accuracy_score(y_true_age, y_pred_age), 4),
        "age_adjacent_1_accuracy_pct": round(100.0 * float(np.mean(adj_hits)), 4),
        "age_macro_f1": round(float(f1_score(y_true_age, y_pred_age, labels=age_labels, average="macro", zero_division=0)), 4),
        "gender_accuracy_pct": round(100.0 * accuracy_score(y_true_gen, y_pred_gen), 4),
        "gender_macro_f1": round(float(f1_score(y_true_gen, y_pred_gen, labels=gender_labels, average="macro", zero_division=0)), 4),
    }
    (out_dir / "eval_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()