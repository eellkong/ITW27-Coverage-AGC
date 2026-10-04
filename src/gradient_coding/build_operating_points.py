#!/usr/bin/env python3
"""Turn the raw engine output into the two supported-point tables of the figure.

Inputs (written by src/engine/bellman_dp.cpp)
    data/cr_points_cyclic.csv    --mode coverage   , columns:
                                   b, expected_delay, expected_error, expected_workers
    data/aa_points_cyclic.csv    --mode gridpoints , columns:
                                   expected_error, expected_delay, representative_lambda

Outputs
    data/ct_supported_points.csv    b, expected_delay, expected_error
    data/aa_supported_points.csv   expected_delay, expected_error,
                                   representative_lambda, on_lower_convex_hull

Definitions implemented here
----------------------------
* A point is **supported** when it lies on the lower convex hull of the
  (delay, error) operating points, i.e. when it is optimal for some strictly
  positive weighting of the bi-objective problem.  The convex frontier is then
  obtained by protocol-level randomization between adjacent supported points.
* Coverage-triggered (CT) points are already deterministic: one point per
  integer threshold b = b_min..K.  No deduplication is needed, but the hull
  filter is applied anyway so the two families are treated identically.
* Assignment-aware (AA) points come from the uniform-lambda sweep and are
  deduplicated by the engine on the exact (E, D) pair; here they are additionally
  labelled with hull membership.

No inset geometry is produced here.  The inset rule belongs solely to the
plotting stage (`single_AA` in gradient_coding/figure.py), so there is exactly one
implementation of it in the package.
"""
from __future__ import annotations

import csv

import numpy as np

from gradient_coding.config import BMIN, DATA, K, VAL


def lower_hull(d, e):
    """Lower convex hull of the (delay, error) points, left to right.

    Returns the hull vertices in increasing delay.  A cross product <= 0 pops the
    middle point, i.e. only strictly convex (supported) corners survive.
    """
    pts = sorted(zip(np.asarray(d).tolist(), np.asarray(e).tolist()))
    env = []
    for p in pts:
        while len(env) >= 2:
            a, b = env[-2], env[-1]
            cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
            if cross <= 0.0:
                env.pop()
            else:
                break
        env.append(p)
    return env


def fmt(x: float) -> str:
    return f"{x:.21g}"


def main() -> None:
    VAL.mkdir(exist_ok=True)
    ct_raw = list(csv.DictReader(open(DATA / "cr_points_cyclic.csv")))
    aa_raw = list(csv.DictReader(open(DATA / "aa_points_cyclic.csv")))

    # ---- completeness of the threshold family ------------------------------
    bs = sorted(int(r["b"]) for r in ct_raw)
    want = list(range(BMIN, K + 1))
    if bs != want:
        raise SystemExit(f"CT thresholds {bs} != expected {want}")
    for r in ct_raw:
        workers = float(r["expected_workers"])
        if not (1.0 <= workers <= K):
            raise SystemExit(f"implausible expected_workers for b={r['b']}: {workers}")

    # ---- CT table -----------------------------------------------------------
    ct = sorted((float(r["expected_delay"]), float(r["expected_error"]), int(r["b"]))
                for r in ct_raw)
    ct_hull = set(lower_hull([p[0] for p in ct], [p[1] for p in ct]))
    with open(DATA / "ct_supported_points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["b", "expected_delay", "expected_error"])
        for d, e, b in ct:
            w.writerow([b, fmt(d), fmt(e)])
    n_ct_hull = sum(1 for d, e, _ in ct if (d, e) in ct_hull)

    # ---- AA table -----------------------------------------------------------
    aa = sorted((float(r["expected_delay"]), float(r["expected_error"]),
                 float(r["representative_lambda"])) for r in aa_raw)
    aa_hull = set(lower_hull([p[0] for p in aa], [p[1] for p in aa]))
    with open(DATA / "aa_supported_points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["expected_delay", "expected_error", "representative_lambda",
                    "on_lower_convex_hull"])
        for d, e, lam in aa:
            on = int((d, e) in aa_hull)
            w.writerow([fmt(d), fmt(e), fmt(lam), on])
    n_aa_hull = sum(1 for d, e, _ in aa if (d, e) in aa_hull)

    # ---- monotonicity sanity: error must not increase with delay ------------
    for label, pts in (("CT", ct), ("AA", aa)):
        es = [p[1] for p in pts]
        if any(es[i + 1] > es[i] + 1e-15 for i in range(len(es) - 1)):
            raise SystemExit(f"{label}: expected error is not non-increasing in delay")
    if abs(aa[0][1] - ct[0][1]) > 1e-12:
        raise SystemExit("AA and CT disagree on the b = b_min operating point")

    print(f"CT : {len(ct)} deterministic points, b = {BMIN}..{K}, "
          f"{n_ct_hull} on the lower convex hull")
    print(f"AA : {len(aa)} distinct lambda-sweep points, {n_aa_hull} on the lower "
          "convex hull")
    print("wrote data/ct_supported_points.csv and data/aa_supported_points.csv")


if __name__ == "__main__":
    main()