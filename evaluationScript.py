import re
import statistics
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

# Force UTF-8 output on Windows consoles to prevent charmap crashes
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MODEL_ID = "roneneldan/TinyStories-33M"
TOKENIZER_ID = "EleutherAI/gpt-neo-125M"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading {MODEL_ID} on {device}...")

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(device)
model.eval()


def generate_200_sentence_story(seed: int) -> list[str]:
    """
    Generates a continuous story in chunks until 200 valid sentences are collected.
    Resets cleanly at <|endoftext|> boundaries so the story stays coherent.
    """
    set_seed(seed)

    current_text = "Once upon a time, there was a little"
    collected_sentences = []

    while len(collected_sentences) < 200:
        inputs = tokenizer(
            current_text, return_tensors="pt", truncation=True, max_length=400
        ).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                repetition_penalty=1.15,
                pad_token_id=tokenizer.eos_token_id,
            )

        new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
        chunk = tokenizer.decode(new_tokens, skip_special_tokens=False)

        if tokenizer.eos_token in chunk:
            chunk = chunk.replace(tokenizer.eos_token, " The next day, ")

        current_text += chunk

        raw_sents = re.split(r"(?<=[.!?])\s+", current_text.strip())
        complete_sents = raw_sents[:-1]

        collected_sentences = [
            s.strip() for s in complete_sents if len(s.strip().split()) >= 4
        ]

    return collected_sentences[:200]


def clean_word(word: str) -> str:
    """Lowercases and strips punctuation for fair comparison."""
    return re.sub(r"^[^\w']+|[^\w']+$", "", word.lower())


def predict_last_word(prompt: str) -> str:
    """
    Feeds the truncated sentence (without trailing space) to the model
    and extracts the first predicted word using greedy decoding.
    """
    inputs = tokenizer(prompt.rstrip(), return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=4,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
    generated_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    if not generated_text:
        return ""
    return generated_text.split()[0]


def evaluate_run(run_idx: int, seed: int) -> float:
    print(f"\nGenerating 200-sentence story for Run {run_idx} (seed={seed})...")
    sentences = generate_200_sentence_story(seed)

    correct = 0
    examples = []

    for sent in sentences:
        words = sent.split()
        target_word = words[-1]
        truncated_prompt = " ".join(words[:-1])

        predicted_word = predict_last_word(truncated_prompt)

        is_match = clean_word(predicted_word) == clean_word(target_word)
        if is_match:
            correct += 1

        if len(examples) < 5:
            examples.append((truncated_prompt, target_word, predicted_word, is_match))

    accuracy = (correct / len(sentences)) * 100
    print(f"--- Run {run_idx} Results ---")
    print(f"Accuracy: {correct}/{len(sentences)} ({accuracy:.2f}%)")
    print("Sample predictions:")
    for prompt, target, pred, match in examples:
        status = "MATCH" if match else "MISS "
        print(f"  [{status}] \"{prompt} ___\" | Actual: {target} | Pred: {pred}")

    return accuracy


if __name__ == "__main__":
    seeds = [42, 101, 2026]
    scores = [evaluate_run(i + 1, seed) for i, seed in enumerate(seeds)]

    print("\n==============================")
    print(f"Run Accuracies : {[round(s, 2) for s in scores]}")
    print(f"Mean Accuracy  : {statistics.mean(scores):.2f}%")
    print(f"Std Deviation  : {statistics.stdev(scores):.2f}%")
    print("==============================")