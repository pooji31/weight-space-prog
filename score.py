import argparse
import csv
import re
import sys
import warnings
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Suppress repetitive HuggingFace resume_download FutureWarnings
warnings.filterwarnings("ignore", category=FutureWarning)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TOKENIZER_ID = "EleutherAI/gpt-neo-125M"


def normalize(word: str) -> str:
    """Lowercases and strips punctuation for fair comparison."""
    return re.sub(r"^[^\w']+|[^\w']+$", "", word.lower()).strip()


def score_file(model_id: str, input_csv: str, output_csv: str, run_label: str, batch_size: int = 32):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    model.eval()

    rows = []
    with open(input_csv, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((row["id"], row["start"].rstrip(), row["answer"]))

    results = []
    correct_count = 0

    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        prompts = [item[1] for item in batch]

        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=4,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        for idx, (row_id, _, target_answer) in enumerate(batch):
            new_tokens = output_ids[idx][prompt_len:]
            pred_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            pred_word = pred_text.split()[0] if pred_text else ""

            is_right = 1 if normalize(pred_word) == normalize(target_answer) else 0
            correct_count += is_right
            results.append((row_id, is_right))

    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "right"])
        writer.writerows(results)

    total = len(rows)
    accuracy = (correct_count / total) * 100 if total else 0.0

    print("\n" + "=" * 54)
    print(f"  {run_label}")
    print("=" * 54)
    print(f"  Model       : {model_id}")
    print(f"  Dataset     : {input_csv} ({total} sentences)")
    print(f"  Score       : {correct_count} / {total} ({accuracy:.2f}%)")
    print(f"  Saved To    : {output_csv}")
    print("=" * 54)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score causal LM on sentence completion CSV.")
    parser.add_argument("--model", type=str, default="roneneldan/TinyStories-33M")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--title", type=str, default="EVALUATION RUN")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    score_file(args.model, args.input, args.output, args.title, args.batch_size)