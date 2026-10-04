#!/usr/bin/env python3
"""PR-GC benchmark points on the frozen consecutive cyclic assignment.

Source
------
Sahasrajit Sarmasarkar, V. Lalitha, Nikhil Karamchandani,
"On Gradient Coding With Partial Recovery",
IEEE Trans. Commun. 71(2):644-659, 2023.

Construction used (Sec. V, Def. 5 + Thm. 4, communication load m = 1)
---------------------------------------------------------------------
A cyclic GC scheme with n = k data subsets is DEFINITION 5: worker W_i is
assigned the consecutive data subsets D_i .. D_{1 + ((l*n + i - 2) mod n)}.
For partial recovery with beta = ceil(alpha*n) gradients recoverable under s
stragglers, Thm. 4 gives computation load

    r = s + 1 + beta - n        (blocks per worker)

and requires r | beta.  Each worker transmits the unweighted sum of the
gradients of all its r assigned subsets; the master then selects beta/r
available workers whose cyclic r-sets are pairwise disjoint and adds their
messages, obtaining the EXACT sum of exactly beta block gradients.

Admissibility for M = K = 12, d = 4
-----------------------------------
r must equal d = 4, so s = M + d - 1 - beta, and r | beta.  Enumerating
beta in 1..12 with s in 1..M leaves exactly three settings:

    (beta, s, j) = (4, 11, 1), (8, 7, 5), (12, 3, 9)

Six further settings satisfy r = 4 but have 4 not dividing beta; they exist only
with communication load m = 2 (Thm. 6), which changes the communication model,
so they are excluded from the plots and recorded in prgc_excluded_configs.csv.
Three settings are outright inadmissible.

Plotted quantity
----------------
PR-GC natively recovers a partial SUM, not an l2 approximation.  To place it on
the same feasible set as CT/AA the recovered indicator is normalized to unit
coefficient mass:

    a = (1/q) * 1_I ,   |I| = q = beta ,   e = 1/q - 1/K

i.e. {1/6, 1/24, 0}.  Because the recovered block set I depends on which
size-j subsets are available, EVERY one of the binom(M,j) subsets is enumerated
and the master-side disjoint-family search is run for each; the per-subset error
is constant (asserted, spread < 1e-15), which is itself a useful check.

Outputs (all under data/):
    normalized_prgc_cyclic_points.csv
    prgc_excluded_configs.csv
    validation/prgc_internal_checks.json
and, only with --diagnostics, data/diagnostics/unnormalized_prgc_per_subset.csv.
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

# (beta, s) settings plotted; see module docstring for the admissibility argument
COMPARABLE = [(4, 11), (8, 7), (12, 3)]
# (beta, s, messages_per_worker): exist only at communication load m = 2 (Thm. 6)
NON_COMPARABLE = [(5, 10, 2), (6, 9, 2), (7, 8, 2), (9, 6, 2), (10, 5, 2), (11, 4, 2)]
INADMISSIBLE = [(1, 14), (2, 13), (3, 12)]


def find_disjoint_family(masks, available, need):
    """Backtracking search for `need` available workers whose cyclic r-sets are
    pairwise disjoint (the master's decoding step of Thm. 4)."""
    order = sorted(available)
    chosen = []

    def bt(pos):
        if len(chosen) == need:
            return True
        if len(order) - pos < need - len(chosen):
            return False
        for idx in range(pos, len(order)):
            w = order[idx]
            if all(masks[w] & masks[c] == 0 for c in chosen):
                chosen.append(w)
                if bt(idx + 1):
                    return True
                chosen.pop()
        return False

    return list(chosen) if bt(0) else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--diagnostics", action="store_true",
                    help="also write the per-subset unnormalized (1/K)1_I vectors "
                         "under data/diagnostics/ (not plotted, not validated; "
                         "regenerate on demand)")
    args = ap.parse_args()

    A = load_assignment()
    masks = [int(sum(1 << k for k in range(K) if A[m][k])) for m in range(M)]
    DATA.mkdir(exist_ok=True)
    VAL.mkdir(exist_ok=True)
    if args.diagnostics:
        DIAG.mkdir(exist_ok=True)

    rows, diag_rows = [], []
    checks = {"assignment_sha256": ASSIGN_SHA, "settings": {}}

    for beta, s in COMPARABLE:
        # r = s + 1 + beta - n must equal d, and r must divide beta (Thm. 4)
        assert beta % D == 0 and s == M + D - 1 - beta
        j = M - s                       # number of fastest workers decoded from
        q = beta                       # exactly q = beta block gradients recovered
        e_norm = 1.0 / q - 1.0 / K      # plotted error on the unit-mass feasible set
        e_unc = (K - q) / K ** 2       # unnormalized (1/K)1_I scale, diagnostic
        n_subsets = 0
        spread = 0.0
        for S in itertools.combinations(range(M), j):
            n_subsets += 1
            fam = find_disjoint_family(masks, list(S), q // D)
            assert fam is not None, (beta, s, S)
            recovered = 0
            for w in fam:
                assert recovered & masks[w] == 0     # disjointness
                recovered |= masks[w]
            assert recovered.bit_count() == q       # exactly q distinct blocks
            covered = np.array([1.0 if (recovered >> k) & 1 else 0.0 for k in range(K)])
            a_norm = covered / q
            assert abs(float(a_norm.sum()) - 1.0) < 1e-15
            assert np.all(a_norm[covered == 0] == 0.0)
            e = float(np.sum((a_norm - np.ones(K) / K) ** 2))
            spread = max(spread, abs(e - e_norm))   # must be constant across subsets
            if args.diagnostics:
                diag_rows.append({
                "method": "prgc_unnormalized", "j": j, "beta": beta,
                "subset": "-".join(str(w + 1) for w in S),
                "recovered_blocks": "-".join(str(k + 1) for k in range(K)
                                             if (recovered >> k) & 1),
                **{f"coeff_{k + 1}": f"{covered[k] / K:.17g}" for k in range(K)},
                "mass": f"{covered.sum() / K:.17g}",
                "squared_error_vs_average_target": f"{e_unc:.17g}",
                "notes": "unnormalized (1/K)*1_I; diagnostic only (not plotted)",
            })
        assert n_subsets == comb(M, j)
        assert spread < 1e-15, spread
        rows.append({
            "method": "normalized_prgc", "assignment": "cyclic",
            "j": j, "stragglers": s,
            "expected_delay": expected_delay(j),
            "expected_coefficient_error": e_norm,
            "admissible": "yes",
            "source_section": "[TC`23] Sarmasarkar, Lalitha, Karamchandani, Sec. V Def. 5 "
                              "+ Thm. 4; Appendix I; m=1; vector normalized to mass 1",
            "notes": f"beta={beta}, recovers q={q} blocks as {q // D} disjoint cyclic "
                     f"{D}-sets; a=(1/q)1_I (mass 1, zero outside I); "
                     f"error = 1/q-1/K = {e_norm:.17g}",
            "beta": beta, "recovered_blocks_q": q,
            "coefficient_rule": "(1/q) * 1_I", "vector_mass": "1",
            "aggregate_target": "(1/K) 1_K", "messages_per_worker": 1,
            "computation_load": f"{D}/{K}", "comparable": "yes",
            "subsets_enumerated": n_subsets,
        })
        checks["settings"][f"beta={beta}"] = {
            "j": j, "s": s, "subsets": n_subsets, "normalized_error": e_norm,
            "unnormalized_error_diagnostic": e_unc, "error_spread": spread,
            "delay": expected_delay(j)}

    fields = ["method", "assignment", "j", "stragglers", "expected_delay",
              "expected_coefficient_error", "admissible", "source_section", "notes",
              "beta", "recovered_blocks_q", "coefficient_rule", "vector_mass",
              "aggregate_target", "messages_per_worker", "computation_load",
              "comparable", "subsets_enumerated"]
    with open(DATA / "normalized_prgc_cyclic_points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            out = dict(r)
            out["expected_delay"] = f"{r['expected_delay']:.17g}"
            out["expected_coefficient_error"] = \
                f"{r['expected_coefficient_error']:.17g}"
            w.writerow(out)

    if args.diagnostics:
        diag_fields = ["method", "j", "beta", "subset", "recovered_blocks",
                       *[f"coeff_{k + 1}" for k in range(K)],
                       "mass", "squared_error_vs_average_target", "notes"]
        with open(DIAG / "unnormalized_prgc_per_subset.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=diag_fields)
            w.writeheader()
            for r in diag_rows:
                w.writerow(r)

    # ---- settings that are NOT plotted, with the reason ----------------------
    ex_fields = ["beta", "alpha", "s_stragglers", "j", "messages_per_worker",
                 "status", "reason", "source_section"]
    with open(DATA / "prgc_excluded_configs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ex_fields)
        w.writeheader()
        for beta, s, m in NON_COMPARABLE:
            w.writerow({
                "beta": beta, "alpha": f"{beta / M:.17g}", "s_stragglers": s,
                "j": M - s, "messages_per_worker": m,
                "status": "admissible_non_comparable",
                "reason": "Theorem 6 construction requires communication load m=2 "
                          "messages per worker; frozen experiment uses m=1, so the "
                          "communication model is not preserved (excluded from the plots)",
                "source_section": "[TC`23] Sec. V Thm. 6; Appendix II"})
        for beta, s in INADMISSIBLE:
            w.writerow({
                "beta": beta, "alpha": f"{beta / M:.17g}", "s_stragglers": s,
                "j": M - s if s <= M else "", "messages_per_worker": "",
                "status": "inadmissible",
                "reason": ("s > n: outside the (alpha,s)-feasibility range" if s > M else
                           "j = 0 workers: no message available to the master; "
                           "degenerate operating point"),
                "source_section": "[TC`23] Sec. II Def. 3; Sec. V"})

    with open(VAL / "prgc_internal_checks.json", "w") as f:
        json.dump({"assignment_sha256": ASSIGN_SHA, "settings": checks["settings"],
                   "non_comparable": [{"beta": b, "s": s, "m": m}
                                      for b, s, m in NON_COMPARABLE],
                   "inadmissible": [{"beta": b, "s": s} for b, s in INADMISSIBLE]},
                  f, indent=2, sort_keys=True)

    for r in rows:
        print(f"PR-GC beta={r['beta']:>2}: j={r['j']:>2}, s={r['stragglers']:>2}, "
              f"E[e]={r['expected_coefficient_error']:.12g}")
    print(f"wrote data/normalized_prgc_cyclic_points.csv ({len(rows)} points),")
    print("wrote data/prgc_excluded_configs.csv")
    print("wrote validation/prgc_internal_checks.json")
    if args.diagnostics:
        print(f"wrote data/diagnostics/unnormalized_prgc_per_subset.csv "
              f"({len(diag_rows)} rows)")


if __name__ == "__main__":
    main()