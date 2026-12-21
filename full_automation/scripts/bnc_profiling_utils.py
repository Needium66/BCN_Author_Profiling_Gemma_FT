import argparse
import re
from typing import Tuple
from datasets import Dataset, load_dataset


def slugify_model_id(model_id: str) -> str:
    """Convert 'google/gemma-2-9b' into 'gemma-2-9b' for clean directory paths."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model_id.strip()).strip("-")


def parse_train_args(default_model_id: str, default_run_tag: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Fine-tune Gemma profiler ({default_run_tag}) on Spoken BNC2014."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=default_model_id,
        help=f"Hugging Face model ID or local path (default: {default_model_id})",
    )
    parser.add_argument(
        "--data-file",
        type=str,
        default="train_data.jsonl",
        help="Path to JSONL dataset file (default: train_data.jsonl)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for saved model/adapters (default: ./outputs/<model_slug>/<run_tag>)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Per-device train batch size (default: 4)",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="Gradient accumulation steps (default: 4)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs (default: 3)",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=256,
        help="Max sequence length for SFT (default: 256)",
    )
    args = parser.parse_args()
    if not args.output_dir:
        model_slug = slugify_model_id(args.model_id)
        args.output_dir = f"./outputs/{model_slug}/{default_run_tag}"
    return args


def load_bnc_splits(
    data_file: str = "train_data.jsonl",
    seed: int = 42,
    test_size: float = 0.1,
) -> Tuple[Dataset, Dataset]:
    """Load Spoken BNC2014 JSONL and apply deterministic 90/10 split (seed=42)."""
    raw_ds = load_dataset("json", data_files=data_file, split="train")
    splits = raw_ds.train_test_split(test_size=test_size, seed=seed)
    return splits["train"], splits["test"]


def build_profiling_prompt(conversation: str) -> str:
    """Build inference/training prompt from a Spoken BNC2014 utterance."""
    return (
        "Analyze the following spoken utterance and predict the speaker's "
        "2-year age cohort and gender.\n\n"
        f"Utterance: {conversation.strip()}\n"
        "Profile:"
    )


def format_target_label(age: str, gender: str) -> str:
    """Format ground-truth age cohort and gender target."""
    return f" Age: {str(age).strip()} | Gender: {str(gender).strip()}"


def format_sft_examples(dataset: Dataset) -> Dataset:
    """Map dataset rows into 'text' sequences for SFTTrainer."""
    def _format_row(example):
        prompt = build_profiling_prompt(example["conversation"])
        target = format_target_label(example["age"], example["gender"])
        return {"text": f"{prompt}{target}"}

    return dataset.map(
        _format_row,
        remove_columns=dataset.column_names,
        desc="Formatting forensic profiling prompts",
    )