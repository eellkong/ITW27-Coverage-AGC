#!/usr/bin/env python3
"""Combine the three raw benchmark tables into one processed benchmark table.

Input  (data/, written by gradient_coding.benchmarks.raviv_agc and
           gradient_coding.benchmarks.sarmasarkar_prgc)
    normalized_linear_decoder_cyclic_points.csv
    normalization_constrained_optimal_decoder_cyclic_points.csv
    normalized_prgc_cyclic_points.csv

Output (data/)
    cyclic_benchmark_points.csv   one row per (method, j) operating point

Provenance only: the plotting stage reads the three per-method tables directly.
This combined table exists so that all benchmark operating points can be
inspected in one place without knowing the file layout.
"""
from __future__ import annotations

import csv

from gradient_coding.config import DATA

FILES = ["normalized_linear_decoder_cyclic_points.csv",
         "normalization_constrained_optimal_decoder_cyclic_points.csv",
         "normalized_prgc_cyclic_points.csv"]

COMMON = ["method", "assignment", "j", "stragglers", "expected_delay",
          "expected_coefficient_error", "admissible", "comparable",
          "source_section", "notes"]


def main() -> None:
    rows = []
    for name in FILES:
        for r in csv.DictReader(open(DATA / name)):
            r.setdefault("comparable", "yes")
            rows.append(r)
    fields = COMMON + ["method_params"]
    with open(DATA / "cyclic_benchmark_points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            extra = {k: v for k, v in r.items()
                     if k not in COMMON and k != "method_params"}
            w.writerow({**{k: r.get(k, "") for k in COMMON},
                        "method_params": "; ".join(f"{k}={v}"
                                                   for k, v in sorted(extra.items()))})
    print(f"wrote data/cyclic_benchmark_points.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
