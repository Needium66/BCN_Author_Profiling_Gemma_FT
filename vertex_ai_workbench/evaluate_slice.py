import re
from collections import Counter
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from bnc_profiling_utils import build_profiling_prompt, load_bnc_splits

BASE_MODEL_ID = "google/gemma-2-9b"
ADAPTER_DIR = "./outputs/gemma-2-9b/slice_3k_shuffled_ep2"
DATA_FILE = "slice_3k_shuffled.jsonl"
MAX_NEW_TOKENS = 24
PATTERN = re.compile(r"Age:\s*([^|\n]+?)\s*\|\s*Gender:\s*([^\n]+)", re.IGNORECASE)


def parse_prediction(text: str) -> tuple[str | None, str | None]:
    match = PATTERN.search(text.strip())
    if not match:
        return None, None
    return match.group(1).strip(), match.group(2).strip()


def compute_accuracy(y_true: list[str], y_pred: list[str]) -> float:
    if not y_true:
        return 0.0
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return correct / len(y_true)


def compute_macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return 0.0
    f1_scores = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        denom = 2 * tp + fp + fn
        f1_scores.append((2 * tp / denom) if denom > 0 else 0.0)
    return sum(f1_scores) / len(f1_scores)


def main() -> None:
    _, test_ds = load_bnc_splits(data_file=DATA_FILE, seed=42)
    print(f"Evaluating on {len(test_ds)} held-out rows from {DATA_FILE}...")

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()

    y_age_true, y_age_pred = [], []
    y_gen_true, y_gen_pred = [], []
    parsed_count = 0
    sample_rows = []

    for idx, row in enumerate(test_ds):
        prompt = build_profiling_prompt(row["conversation"])
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        completion = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()
        pred_age, pred_gen = parse_prediction(completion)

        true_age = str(row["age"]).strip()
        true_gen = str(row["gender"]).strip()

        if pred_age is not None and pred_gen is not None:
            parsed_count += 1

        y_age_true.append(true_age)
        y_age_pred.append(pred_age if pred_age is not None else "__UNPARSED__")
        y_gen_true.append(true_gen)
        y_gen_pred.append(pred_gen if pred_gen is not None else "__UNPARSED__")

        if idx < 5:
            sample_rows.append((true_age, true_gen, completion))

    parse_rate = parsed_count / len(test_ds)
    age_acc = compute_accuracy(y_age_true, y_age_pred)
    age_f1 = compute_macro_f1(y_age_true, y_age_pred)
    gen_acc = compute_accuracy(y_gen_true, y_gen_pred)
    gen_f1 = compute_macro_f1(y_gen_true, y_gen_pred)

    print(f"Parse rate:      {parse_rate:.2%} ({parsed_count}/{len(test_ds)})")
    print(f"Age accuracy:    {age_acc:.4f} | Age macro-F1:    {age_f1:.4f}")
    print(f"Gender accuracy: {gen_acc:.4f} | Gender macro-F1: {gen_f1:.4f}")
    print("\nTop predicted ages:", Counter(y_age_pred).most_common(8))
    print("Top predicted genders:", Counter(y_gen_pred).most_common(5))
    print("\nSample predictions (first 5 test rows):")
    for i, (ta, tg, comp) in enumerate(sample_rows):
        print(f"  [{i}] Gold: Age={ta} | Gender={tg}  -->  Gen: {comp!r}")


if __name__ == "__main__":
    main()