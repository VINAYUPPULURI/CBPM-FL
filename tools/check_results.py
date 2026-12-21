"""Check the published aggregate tables without training models or loading traffic."""
import csv
import itertools
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "final_review"


def rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    expected = set(itertools.product(
        ("NB", "CIC"), (6, 12), ("IID", "Skew"), (2, 4, 8), ("FedAvg", "FedProx")
    ))
    tests = [r for r in rows("tests.csv") if r["family"] == "primary"]
    wins = significant = 0
    for row in tests:
        key = (row["dataset"], float(row["k"]), row["split"], float(row["b"]), row["right"])
        require(key in expected, f"Duplicate or unexpected comparison {key}")
        expected.remove(key)
        require(row["left"] == "Proposed" and int(row["n"]) == 24, f"Unexpected pairing {key}")
        delta = float(row["left_F1"]) - float(row["right_F1"])
        require(math.isclose(delta, float(row["delta"]), abs_tol=1e-8), f"F1 mismatch {key}")
        supported = all(float(row[k]) < .05 for k in ("paired_t_holm", "wilcoxon_holm"))
        require(str(supported) == row["both_holm"], f"Test flag mismatch {key}")
        wins += delta > 0
        significant += supported and delta > 0
    require(not expected, f"Missing comparisons {expected}")
    require((wins, significant) == (48, 46), "Primary counts differ from README")
    print(f"Primary comparisons: {wins}/48 positive, {significant}/48 supported by both tests")

    benchmark = {r["method"]: r for r in rows("benchmark.csv")}
    for method in ("Proposed", "FedAvg", "FedProx"):
        column = "left_F1" if method == "Proposed" else "right_F1"
        for dataset in ("NB", "CIC"):
            values = [float(r[column]) for r in tests if r["dataset"] == dataset
                      and r["right"] == ("FedAvg" if method == "Proposed" else method)]
            score = float(benchmark[method][dataset])
            require(math.isclose(mean(values), score, abs_tol=1e-7), f"{method} {dataset} mean mismatch")
        print(f"{method:10}  N-BaIoT {float(benchmark[method]['NB']):.3f}%  CICIoT2023 {float(benchmark[method]['CIC']):.3f}%")


if __name__ == "__main__":
    main()
