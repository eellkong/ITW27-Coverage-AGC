#!/usr/bin/env python3
"""AGC-LD and AGC-OD benchmark points on the frozen consecutive cyclic assignment.

Source of both decoders
-----------------------
Netanel Raviv, Itzhak Tamo, Rashish Tandon, Alexandros G. Dimakis,
"Gradient Coding From Cyclic MDS Codes and Expander Graphs",
IEEE Trans. Inf. Theory 66(12):7475-7494, 2020.

  * Encoding matrix  B = A_G / d, i.e. the normalized adjacency matrix of the
    d-regular assignment graph (Sec. VI, "Approximate gradient coding from
    expander graphs").  For the cyclic assignment A_G = A.
  * Linear decoder (LD, Sec. VI eq. (4) together with a(K) = 1 + u_K):
        (a(K) B)_k = (c_k / d) * (1 + s/(M-s)),   c_k = #{m in K : k in A_m},
        s = M - |K|
    After normalizing to unit coefficient mass (see below) the LD weights are
    therefore PROPORTIONAL TO THE COVERAGE COUNTS c_k.  Complexity O(M).
  * Optimal decoder (OD, Sec. VII-A eq. (6)): the least-squares solution
        argmin_a || a B(S,:) - 1_K ||_2
    has no theoretical guarantee in the source paper; it is an empirical
    improvement only.  Complexity O(M^3).

Common feasible set
-------------------
Every method plotted in this paper lives on the SAME feasible set of aggregate
coefficient vectors, so that the error is comparable across methods:

    a_k = 0   for blocks unavailable to the returned workers
    sum_k a_k = 1                              (unit coefficient mass)
    e(a)  = || a - (1/K) 1_K ||_2^2           (target: the block average)

The LD vector is therefore normalized by its own sum, and the OD solution is the
row-space projection of 1_K rescaled to unit mass.  The original unnormalized
(sum-target-scale) vectors are preserved as diagnostics but are NOT plotted.

Computation
-----------
For each j = 1..M the expected error is the EXACT average over all
binom(M, j) size-j fastest-worker subsets.  No Monte Carlo is used.  The delay
is E[tau_j] = rho + (H_M - H_{M-j})/mu, with rho counted exactly once.

Outputs (all under data/):
    normalized_linear_decoder_cyclic_points.csv
    normalization_constrained_optimal_decoder_cyclic_points.csv
    validation/agc_internal_checks.json
and, only with --diagnostics, data/diagnostics/unnormalized_agc_per_subset.csv.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from math import comb

import numpy as np

from gradient_coding.config import (
    ASSIGN_SHA, DATA, D, K, M, VAL, expected_delay, load_assignment,
)

DIAG = DATA / "diagnostics"

LD_CSV = "normalized_linear_decoder_cyclic_points.csv"
OD_CSV = "normalization_constrained_optimal_decoder_cyclic_points.csv"

FIELDS = ["method", "assignment", "j", "stragglers", "expected_delay",
          "expected_coefficient_error", "admissible", "source_section", "notes",
          "coefficient_rule", "vector_mass", "aggregate_target",
          "subsets_enumerated"]


def row_space_projection_ones(B_S: np.ndarray) -> np.ndarray:
    """P_S(1_K): least-squares projection of the all-ones vector onto the row
    space of B_S.  Support-exact: zero outside the covered blocks."""
    u, *_ = np.linalg.lstsq(B_S.T, np.ones(K), rcond=None)
    return B_S.T @ u


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--diagnostics", action="store_true",
                    help="also write the per-subset unnormalized (sum-target-scale) "
                         "vectors under data/diagnostics/ (large; not plotted, not "
                         "validated; regenerate on demand)")
    args = ap.parse_args()

    A = np.array(load_assignment(), dtype=np.int64)
    B = A.astype(np.float64) / D
    target_avg = np.ones(K) / K
    DATA.mkdir(exist_ok=True)
    VAL.mkdir(exist_ok=True)
    if args.diagnostics:
        DIAG.mkdir(exist_ok=True)

    ld_rows, od_rows, diag_rows = [], [], []
    diag_fields = (["method", "j", "subset"]
                   + [f"coeff_{k + 1}" for k in range(K)]
                   + ["mass", "squared_error_vs_average_target", "notes"])
    checks = {"assignment_sha256": ASSIGN_SHA, "per_j": {}, "j1_worker_checks": {}}

    for j in range(1, M + 1):
        e_ld, e_od = [], []
        n_subsets = 0
        for S in itertools.combinations(range(M), j):
            n_subsets += 1
            c = A[list(S)].sum(axis=0).astype(np.float64)      # coverage counts c_k

            # -- AGC-LD: paper sum-target scale, then normalized to mass 1
            a_ld_unc = (M / (j * D)) * c                        # mass M == K
            a_ld = a_ld_unc / a_ld_unc.sum()                    # mass 1
            e_ld.append(float(np.sum((a_ld - target_avg) ** 2)))

            # -- AGC-OD: unconstrained projection is a diagnostic only;
            #    the plotted vector is the mass-1 rescaling of the projection.
            B_S = B[list(S)]
            P1 = row_space_projection_ones(B_S)
            v_unc = P1 / K
            e_unc = float(np.sum((v_unc - target_avg) ** 2))
            v_con = P1 / float(np.sum(P1 ** 2))                 # mass 1
            e_od.append(float(np.sum((v_con - target_avg) ** 2)))

            # -- invariants: mass 1 and support-exact zeros
            assert abs(float(v_con.sum()) - 1.0) < 1e-12, (j, v_con.sum())
            assert abs(float(a_ld.sum()) - 1.0) < 1e-12, (j, a_ld.sum())
            covered = c > 0
            assert np.all(np.abs(v_con[~covered]) == 0.0), \
                "constrained decoder has weight on unavailable blocks"
            assert np.all(np.abs(a_ld[~covered]) == 0.0)

            if args.diagnostics:
                diag_rows.append({
                    "method": "linear_decoder_unnormalized", "j": j,
                    "subset": "-".join(str(w + 1) for w in S),
                    **{f"coeff_{k + 1}": f"{a_ld_unc[k]:.17g}" for k in range(K)},
                    "mass": f"{float(a_ld_unc.sum()):.17g}",
                    "squared_error_vs_average_target":
                        f"{float(np.sum((a_ld_unc / K - target_avg) ** 2)):.17g}",
                    "notes": "paper sum-target scale a_LD=(M/(j*d))*c_S; diagnostic only"})
                diag_rows.append({
                    "method": "optimal_decoder_unconstrained", "j": j,
                    "subset": "-".join(str(w + 1) for w in S),
                    **{f"coeff_{k + 1}": f"{v_unc[k]:.17g}" for k in range(K)},
                    "mass": f"{float(v_unc.sum()):.17g}",
                    "squared_error_vs_average_target": f"{e_unc:.17g}",
                    "notes": "unconstrained least-squares projection; diagnostic only"})

            if j == 1:
                # a single worker recovers 1/d on its own d blocks, i.e. error 1/6
                w = S[0]
                assigned = [k for k in range(K) if A[w, k]]
                if all(abs(v_con[k] - 1.0 / D) < 1e-12 for k in assigned):
                    checks["j1_worker_checks"][f"worker {w + 1}"] = "ok"

        assert n_subsets == comb(M, j)
        e_ld_m, e_od_m = float(np.mean(e_ld)), float(np.mean(e_od))
        delay = expected_delay(j)
        checks["per_j"][j] = {
            "subsets": n_subsets,
            "normalized_linear_decoder_error": e_ld_m,
            "normalization_constrained_optimal_decoder_error": e_od_m,
            "delay": delay,
            "subset_probability_sum": n_subsets * (1.0 / n_subsets),
        }

        common = {"assignment": "cyclic", "j": j, "stragglers": M - j,
                  "expected_delay": delay, "admissible": "yes",
                  "vector_mass": "1", "aggregate_target": "(1/K) 1_K",
                  "subsets_enumerated": n_subsets}
        ld_rows.append({
            **common, "method": "normalized_linear_decoder",
            "expected_coefficient_error": e_ld_m,
            "source_section": "[TIT`20] Raviv et al., Sec. VI eq. (4) with A(K)=u_K+1; "
                              "Sec. VII-A 'linear decoder'; vector normalized to mass 1",
            "notes": "a = c_S/(j*d) = a_LD/sum(a_LD); feasible set identical to CT/AA "
                     "(zero on unavailable blocks, sum 1); exact average over size-j subsets",
            "coefficient_rule": "c_S/(j*d), c_S = received coverage-count vector",
        })
        od_rows.append({
            **common, "method": "normalization_constrained_optimal_decoder",
            "expected_coefficient_error": e_od_m,
            "source_section": "[TIT`20] Raviv et al., Sec. VII-A eq. (6), with the CT/AA "
                              "feasible-set constraint 1_K^T B_S^T u = 1",
            "notes": "v* = P_S(1)/||P_S(1)||^2 (mass 1, zero on unavailable blocks); "
                     "exact average over size-j subsets",
            "coefficient_rule": "P_S(1)/||P_S(1)||^2",
        })

    for name, rows in ((LD_CSV, ld_rows), (OD_CSV, od_rows)):
        with open(DATA / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in rows:
                out = dict(r)
                out["expected_delay"] = f"{r['expected_delay']:.17g}"
                out["expected_coefficient_error"] = \
                    f"{r['expected_coefficient_error']:.17g}"
                w.writerow(out)

    if args.diagnostics:
        with open(DIAG / "unnormalized_agc_per_subset.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=diag_fields)
            w.writeheader()
            for r in diag_rows:
                w.writerow(r)

    # ---- internal consistency checks ----------------------------------------
    for lr, orr in zip(ld_rows, od_rows):
        assert abs(lr["expected_delay"] - orr["expected_delay"]) < 1e-12
    assert len(checks["j1_worker_checks"]) == M, checks["j1_worker_checks"]
    assert abs(ld_rows[0]["expected_coefficient_error"] - 1.0 / 6.0) < 1e-12
    assert abs(od_rows[0]["expected_coefficient_error"] - 1.0 / 6.0) < 1e-12

    with open(VAL / "agc_internal_checks.json", "w") as f:
        json.dump(checks, f, indent=2, sort_keys=True)

    print(f"wrote data/{LD_CSV} ({len(ld_rows)} points, j = 1..{M})")
    print(f"wrote data/{OD_CSV} ({len(od_rows)} points, j = 1..{M})")
    print("wrote validation/agc_internal_checks.json")
    if args.diagnostics:
        print(f"wrote data/diagnostics/unnormalized_agc_per_subset.csv "
              f"({len(diag_rows)} rows)")
    print("j = 1: both decoders give normalized error 1/6 (= 1/d - 1/K, d = 4, K = 12)")


if __name__ == "__main__":
    main()