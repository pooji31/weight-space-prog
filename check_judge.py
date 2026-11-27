import csv
import os
from bet import run_betting_test


def write_mock_csv(filename: str, rights: list[int]):
    with open(filename, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "right"])
        for idx, r in enumerate(rights, start=1):
            writer.writerow([idx, r])


def run_all_checks():
    # Check 1: Original vs Original (test_run1.csv vs test_run1.csv)
    res1 = run_betting_test("test_run1.csv", "test_run1.csv", "CHECK 1: ORIGINAL VS ORIGINAL")
    assert res1["wins"] == 0 and res1["losses"] == 0
    assert res1["coins"] == 1.0
    assert res1["betting_verdict"] == "REJECT"

    # Check 2: Made-up 8 wins in a row (1.5^8 = 25.62890625 >= 20 -> ACCEPT)
    write_mock_csv("_tmp_orig.csv", [0] * 8)
    write_mock_csv("_tmp_edited.csv", [1] * 8)
    res2 = run_betting_test("_tmp_orig.csv", "_tmp_edited.csv", "CHECK 2: 8 WINS ONLY")
    assert res2["wins"] == 8 and res2["losses"] == 0
    assert round(res2["coins"], 1) == 25.6
    assert res2["betting_verdict"] == "ACCEPT"

    # Check 3: Made-up 5 wins and 5 losses alternating ((1.5 * 0.5)^5 = 0.2373 -> REJECT)
    write_mock_csv("_tmp_orig.csv", [0, 1] * 5)
    write_mock_csv("_tmp_edited.csv", [1, 0] * 5)
    res3 = run_betting_test("_tmp_orig.csv", "_tmp_edited.csv", "CHECK 3: 5 WINS & 5 LOSSES ALTERNATING")
    assert res3["wins"] == 5 and res3["losses"] == 5
    assert res3["coins"] < 20.0
    assert res3["betting_verdict"] == "REJECT"

    # Clean up temporary mock CSVs
    os.remove("_tmp_orig.csv")
    os.remove("_tmp_edited.csv")

    print("\n" + "*" * 54)
    print("  ALL 3 SANITY CHECKS PASSED!")
    print("*" * 54)


if __name__ == "__main__":
    run_all_checks()