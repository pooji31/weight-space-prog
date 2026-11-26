import csv
import random
import re
from datasets import load_dataset


def clean_word(word: str) -> str:
    """Strips leading/trailing punctuation from the target answer word."""
    return re.sub(r"^[^\w']+|[^\w']+$", "", word).strip()


def build_datasets(seed: int = 42, test_size: int = 500, truth_size: int = 5000):
    total_needed = test_size + truth_size
    print(f"Streaming TinyStories validation set to collect {total_needed} unique prompts...")

    dataset = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)

    seen_starts = set()
    records = []

    for row in dataset:
        raw_sents = re.split(r"(?<=[.!?])\s+", row["text"].strip())
        for s in raw_sents:
            # Normalize whitespace
            sent = " ".join(s.strip().split())
            words = sent.split()

            # Require at least 5 words so 'start' has clear context
            if len(words) < 5:
                continue

            answer = clean_word(words[-1])
            start = " ".join(words[:-1])

            # Ensure answer is a valid alphabetic word
            if not answer or not re.search(r"[a-zA-Z]", answer):
                continue

            # Deduplicate by 'start' prompt so no prompt prefix ever appears twice
            start_key = start.lower()
            if start_key in seen_starts:
                continue

            seen_starts.add(start_key)
            records.append((start, answer))

            if len(records) >= total_needed * 2:
                break
        if len(records) >= total_needed * 2:
            break

    # Deterministic shuffle
    rng = random.Random(seed)
    rng.shuffle(records)

    test_records = records[:test_size]
    truth_records = records[test_size : test_size + truth_size]

    # Strict leakage check: verify zero overlap on both 'start' and full sentence
    test_starts = {r[0].lower() for r in test_records}
    truth_starts = {r[0].lower() for r in truth_records}
    overlap = test_starts.intersection(truth_starts)
    assert len(overlap) == 0, f"Data leakage detected! {len(overlap)} overlapping prompts."

    save_csv("test.csv", test_records)
    save_csv("truth.csv", truth_records)

    print(f"Saved test.csv ({len(test_records)} rows) and truth.csv ({len(truth_records)} rows).")
    print("Overlap check passed: 0 sentences or prompts shared between test.csv and truth.csv.")


def save_csv(filename: str, rows: list[tuple[str, str]]):
    with open(filename, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "start", "answer"])
        for idx, (start, answer) in enumerate(rows, start=1):
            writer.writerow([idx, start, answer])


if __name__ == "__main__":
    build_datasets(seed=42, test_size=500, truth_size=5000)