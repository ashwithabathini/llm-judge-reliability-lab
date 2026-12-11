#!/usr/bin/env python3
"""Run the full LLM Judge Reliability Lab and write results/."""
import csv
import json
import os

from judge_lab.charts import make_charts
from judge_lab.experiments import run_all


def main():
    os.makedirs("results", exist_ok=True)
    res, convs, _ = run_all()
    with open("results/summary.json", "w") as f:
        json.dump(res, f, indent=2)
    with open("results/alignment_by_metric.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "objective", "binary_accuracy", "likert_exact_accuracy"])
        for m, v in res["alignment"]["by_metric"].items():
            w.writerow([m, v["objective"], round(v["binary_accuracy"], 4),
                        round(v["likert_exact_accuracy"], 4)])
    make_charts(res)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
