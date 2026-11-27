import argparse
import csv


def load_scores(filepath: str) -> dict[int, int]:
    scores = {}
    with open(filepath, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            scores[int(row["id"])] = int(row["right"])
    return scores


def compare_models(orig_file: str, edited_file: str):
    orig = load_scores(orig_file)
    edited = load_scores(edited_file)

    assert orig.keys() == edited.keys(), "ID mismatch between the two score files!"

    ids = sorted(orig.keys())
    wins = 0
    losses = 0
    ties = 0

    for row_id in ids:
        o = orig[row_id]
        e = edited[row_id]
        if e == 1 and o == 0:
            wins += 1
        elif e == 0 and o == 1:
            losses += 1
        else:
            ties += 1

    total = len(ids)
    orig_correct = sum(orig.values())
    edited_correct = sum(edited.values())

    print("\n" + "=" * 54)
    print("  MODEL COMPARISON")
    print("=" * 54)
    print(f"  Original File : {orig_file}")
    print(f"  Edited File   : {edited_file}")
    print("-" * 54)
    print(f"  Original Score: {orig_correct} / {total} ({100 * orig_correct / total:.2f}%)")
    print(f"  Edited Score  : {edited_correct} / {total} ({100 * edited_correct / total:.2f}%)")
    print("-" * 54)
    print(f"  Wins (Edited right, Orig wrong) : {wins}")
    print(f"  Losses (Edited wrong, Orig right): {losses}")
    print(f"  Ties (Both right or both wrong)  : {ties}")
    print("=" * 54)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two model score CSV files.")
    parser.add_argument("--orig", type=str, required=True, help="Original model score CSV")
    parser.add_argument("--edited", type=str, required=True, help="Edited/candidate model score CSV")
    args = parser.parse_args()

    compare_models(args.orig, args.edited)