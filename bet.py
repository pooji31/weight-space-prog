import argparse
import csv


def load_scores(filepath: str) -> dict[int, int]:
    scores = {}
    with open(filepath, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            scores[int(row["id"])] = int(row["right"])
    return scores


def run_betting_test(orig_file: str, edited_file: str, label: str = "BETTING TEST"):
    orig = load_scores(orig_file)
    edited = load_scores(edited_file)

    assert orig.keys() == edited.keys(), "ID mismatch between the two score files!"

    ids = sorted(orig.keys())
    coins = 1.0
    wins = 0
    losses = 0
    ties = 0
    reached_20_at_sentence = None
    reached_20_at_bet = None

    for sentence_num, row_id in enumerate(ids, start=1):
        o = orig[row_id]
        e = edited[row_id]

        if e == 1 and o == 0:
            wins += 1
            coins *= 1.5
        elif e == 0 and o == 1:
            losses += 1
            coins *= 0.5
        else:
            ties += 1
            continue

        if reached_20_at_sentence is None and coins >= 20.0:
            reached_20_at_sentence = sentence_num
            reached_20_at_bet = wins + losses

    betting_verdict = "ACCEPT" if reached_20_at_sentence is not None else "REJECT"
    simple_verdict = "KEEP" if wins > losses else "THROW AWAY"

    print("\n" + "=" * 54)
    print(f"  {label}")
    print("=" * 54)
    print(f"  Original      : {orig_file}")
    print(f"  Edited        : {edited_file}")
    print("-" * 54)
    print(f"  Wins          : {wins}")
    print(f"  Losses        : {losses}")
    print(f"  Ties          : {ties}")
    print(f"  Final Coins   : {coins:.6g}")
    if reached_20_at_sentence is not None:
        print(f"  Reached 20 at : Sentence #{reached_20_at_sentence} (non-tie bet #{reached_20_at_bet})")
    else:
        print("  Reached 20 at : Never")
    print(f"  Betting Rule  : {betting_verdict}")
    print(f"  Simple Rule   : {simple_verdict}")
    print("=" * 54)

    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "coins": coins,
        "reached_20_at_sentence": reached_20_at_sentence,
        "betting_verdict": betting_verdict,
        "simple_verdict": simple_verdict,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sequential betting test comparing two score CSVs.")
    parser.add_argument("--orig", type=str, required=True, help="Original model score CSV")
    parser.add_argument("--edited", type=str, required=True, help="Edited/candidate model score CSV")
    parser.add_argument("--title", type=str, default="BETTING TEST", help="Title for output block")
    args = parser.parse_args()

    run_betting_test(args.orig, args.edited, args.title)