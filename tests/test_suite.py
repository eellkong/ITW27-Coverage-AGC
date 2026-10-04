#!/usr/bin/env python3
"""Test suite for the Figure 1 reproduction.

Run from the repository root::

    PYTHONPATH=src python3 -m unittest discover -s tests -v

These tests deliberately check things the frozen artefacts CANNOT check:

* the engine against an independent exact-rational reference
  (:mod:`reference_ct`), over a range of settings rather than one;
* the closed forms stated in the paper, against the engine;
* the benchmark constructions against the equations in their source papers;
* invariants that must hold for every input, not just the published one.

A frozen-output comparison (``validate.py``) proves the code still produces the
published numbers.  It cannot prove those numbers are right.  That is what this
suite is for.

Standard library only -- no pytest required.
"""
from __future__ import annotations

import csv
import itertools
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(ROOT / "src"))

from reference_ct import (  # noqa: E402
    coverage_bits, coverage_table, ct_reference, find_disjoint_family,
)
from gradient_coding import config as C  # noqa: E402

ENGINE = ROOT / "logs" / "bellman_dp"
_TMP = Path(tempfile.mkdtemp(prefix="fig1_tests."))


def write_assignment(name: str, M: int, K: int, d: int) -> Path:
    p = _TMP / name
    p.write_text("\n".join(
        ",".join("1" if (k - m) % K < d else "0" for k in range(K))
        for m in range(M)) + "\n")
    return p


def run_engine(mode: str, M: int, K: int, d: int, r: int, rho: float, mu: float,
               bmin: int, asg: Path, out: Path, scanL: int | None = None,
               lam: float | None = None):
    cmd = [str(ENGINE), "--mode", mode, "--M", str(M), "--K", str(K),
           "--d", str(d), "--r", str(r), "--rho", repr(rho), "--mu", repr(mu),
           "--bmin", str(bmin), "--assign-csv", str(asg), "--out", str(out)]
    if scanL is not None:
        cmd += ["--scanL", str(scanL)]
    if lam is not None:
        cmd += ["--lam", repr(lam)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(f"engine failed: {p.stderr}")
    return p


class CTPoint(NamedTuple):
    """A coverage-triggered operating point.  Named fields on purpose: a plain
    (delay, error) tuple got silently transposed once already."""
    delay: float
    error: float
    workers: float


def ct_points(M: int, K: int, d: int, rho: float, mu: float, bmin: int):
    asg = write_assignment(f"a{M}_{K}_{d}.csv", M, K, d)
    out = _TMP / f"ct{M}_{K}_{d}_{bmin}.csv"
    run_engine("coverage", M, K, d, d, rho, mu, bmin, asg, out)
    return {int(r["b"]): CTPoint(float(r["expected_delay"]),
                                 float(r["expected_error"]),
                                 float(r["expected_workers"]))
            for r in csv.DictReader(out.read_text().splitlines())}


# --------------------------------------------------------------------------- #
class TestSettingConsistency(unittest.TestCase):
    """The declared model must be internally coherent."""

    def test_md_equals_kr(self):
        self.assertEqual(C.M * C.D, C.K * C.R)

    def test_assignment_hash_and_closed_form(self):
        A = C.load_assignment()          # raises on hash or closed-form mismatch
        self.assertEqual(len(A), C.M)
        self.assertTrue(all(sum(r) == C.D for r in A))

    def test_harmonic_float_and_exact_agree_to_1ulp(self):
        # the float accumulation is deliberate (bit-identity with the accepted
        # data); it must nonetheless be the correctly-rounded value
        for n in range(1, C.M + 1):
            self.assertLess(abs(C.harmonic(n) - float(C.harmonic_exact(n))), 1e-15)

    def test_expected_delay_known_values(self):
        # E[tau_1] = rho + 1/(mu*M);  E[tau_M] = rho + H_M/mu
        self.assertAlmostEqual(C.expected_delay(1), C.RHO + 1.0 / (C.MU * C.M), 15)
        self.assertAlmostEqual(C.expected_delay(C.M),
                               C.RHO + float(C.harmonic_exact(C.M)) / C.MU, 12)


# --------------------------------------------------------------------------- #
class TestEngineAgainstIndependentReference(unittest.TestCase):
    """The engine must agree with a forward, exact-rational reference.

    This is the check that a frozen-output comparison cannot make: it validates
    the *algorithm*, not the *archive*.
    """

    CASES = [(6, 6, 2, 1.0, 1.0), (6, 6, 3, 1.0, 1.0), (8, 8, 2, 1.0, 1.0),
             (8, 8, 4, 2.5, 0.7), (10, 10, 3, 1.0, 1.0), (10, 10, 4, 1.0, 1.0),
             (12, 12, 4, 1.0, 1.0), (12, 12, 4, 0.0, 3.0), (12, 12, 3, 1.5, 2.0)]

    def test_matches_reference_exactly(self):
        checked = 0
        for (M, K, d, rho, mu) in self.CASES:
            got = ct_points(M, K, d, rho, mu, min(d, K))
            for b in sorted({min(d, K), K, (min(d, K) + K) // 2}):
                if b not in got:
                    continue
                e_ref, t_ref, mass = ct_reference(M, K, d, Fraction(str(rho)),
                                                  Fraction(str(mu)), b)
                self.assertEqual(mass, 1, f"terminal mass != 1 at M={M} d={d} b={b}")
                eng = got[b]
                eng_e, eng_t = eng.error, eng.delay
                self.assertAlmostEqual(eng_e, float(e_ref), delta=1e-13,
                                       msg=f"error M={M} d={d} b={b}")
                self.assertAlmostEqual(eng_t, float(t_ref), delta=1e-13,
                                       msg=f"delay M={M} d={d} b={b}")
                checked += 1
        self.assertGreaterEqual(checked, 20)

    def test_self_consistency_across_a_wide_grid(self):
        for M in (6, 8, 10, 12, 14):
            for d in (2, 3, 4, 5):
                if d >= M:
                    continue
                for rho, mu in ((1.0, 1.0), (2.5, 0.7), (0.0, 3.0)):
                    pts = ct_points(M, M, d, rho, mu, min(d, M))
                    errs = [p.error for p in pts.values()]
                    dels = [p.delay for p in pts.values()]
                    self.assertEqual(sorted(pts), list(range(min(d, M), M + 1)))
                    self.assertTrue(all(errs[i + 1] <= errs[i] + 1e-12
                                        for i in range(len(errs) - 1)),
                                    f"error not non-increasing: M={M} d={d}")
                    self.assertTrue(all(dels[i + 1] >= dels[i] - 1e-12
                                        for i in range(len(dels) - 1)),
                                    f"delay not non-decreasing: M={M} d={d}")
                    self.assertAlmostEqual(errs[0], 1.0 / d - 1.0 / M, 13)
                    self.assertAlmostEqual(errs[-1], 0.0, 13)
                    self.assertAlmostEqual(pts[min(d, M)].workers, 1.0, 12,
                                           msg="b=d must stop after one worker")


# --------------------------------------------------------------------------- #
class TestPaperStatements(unittest.TestCase):
    """Closed forms and bounds stated in the paper, checked against the engine."""

    def test_paper_equation_for_expected_delay(self):
        """main.tex eq. (31): E[tau] = sum_j p_j (rho + (H_M - H_{M-j})/mu)."""
        M = K = C.M
        cov, cnt = coverage_table(M, K, C.D)
        for b in (C.BMIN, 2 * C.BMIN, K):
            Nj = {j: sum(1 for s in range(1 << M)
                         if cnt[s] == j and cov[s] >= b) for j in range(M + 1)}
            cdf = [0.0] + [Nj[j] / len(list(itertools.combinations(range(M), j)))
                           for j in range(1, M + 1)]
            p = {j: cdf[j] - cdf[j - 1] for j in range(1, M + 1)}
            p[1] = Nj[1] / M
            self.assertAlmostEqual(sum(p.values()), 1.0, 12)
            tau = sum(p[j] * (C.RHO + float(C.harmonic_exact(M)
                                             - C.harmonic_exact(M - j)) / C.MU)
                      for j in range(1, M + 1))
            e_ref, t_ref, _ = ct_reference(M, K, C.D,
                                          Fraction(str(C.RHO)),
                                          Fraction(str(C.MU)), b)
            self.assertAlmostEqual(tau, float(t_ref), delta=1e-13)

    def test_full_coverage_bound_is_tight(self):
        """|S| >= M-r+1 guarantees full coverage (paper, Sec. V)."""
        M = K = C.M
        cov, cnt = coverage_table(M, K, C.D)
        deficient_8 = sum(1 for s in range(1 << M)
                          if cnt[s] == M - C.R and cov[s] < K)
        deficient_9 = sum(1 for s in range(1 << M)
                          if cnt[s] == M - C.R + 1 and cov[s] < K)
        self.assertGreater(deficient_8, 0, "bound should be tight, not slack")
        self.assertEqual(deficient_9, 0, "bound VIOLATED")

    def test_stopping_count_bound(self):
        """J_b <= M-r+1 (paper, Sec. IV)."""
        M = K = C.M
        cov, cnt = coverage_table(M, K, C.D)
        for b in range(C.BMIN, K + 1):
            deficient = [j for j in range(1, M + 1)
                         if any(cnt[s] == j and cov[s] < b for s in range(1 << M))]
            # b == d: every worker covers exactly d blocks, so the policy always
            # stops at the first completion (J = 1) and there is nothing to bound.
            mx = 1 + max(deficient) if deficient else 1
            self.assertLessEqual(mx, M - C.R + 1, f"J bound violated at b={b}")

    def test_complexity_identity(self):
        """sum_j (M-j) C(M,j) = M * 2^(M-1), the O(M 2^M) bound."""
        M = 12
        lhs = sum((M - j) * len(list(itertools.combinations(range(M), j)))
                  for j in range(M))
        self.assertEqual(lhs, M * 2 ** (M - 1))

    def test_breakpoint_closed_form(self):
        """Sec. V-C: lambda* = [1 + mu r (|C|^-1 - K^-1)]^-1 is where the
        engine's decision at |S| = M-r actually flips."""
        M = K = 12
        r, mu = 4, 1.0          # local names only: never assign to C.*
        asg = write_assignment("flip.csv", M, K, C.D)
        cov, cnt = coverage_table(M, K, C.D)
        states = [s for s in range(1 << M)
                  if cnt[s] == M - r and cov[s] < K]
        self.assertTrue(states, "no non-fully-covered state at |S| = M-r")
        for s in states:
            want = 1.0 / (1.0 + mu * r * (1.0 / cov[s] - 1.0 / K))
            lo, hi = 0.0, 1.0

            def stops(x):
                out = _TMP / "st.bin"
                run_engine("dumpstop", M, K, C.D, r, C.RHO, C.MU, C.BMIN,
                           asg, out, lam=x)
                return bool(out.read_bytes()[s])

            # stop holds on the LOW-lambda side, so raise lo while it still stops
            for _ in range(50):
                mid = (lo + hi) / 2
                if stops(mid):
                    lo = mid
                else:
                    hi = mid
            self.assertAlmostEqual((lo + hi) / 2, want, delta=1e-9,
                                   msg=f"|C|={cov[s]}")


# --------------------------------------------------------------------------- #
class TestBenchmarkConstructions(unittest.TestCase):
    """The benchmark code must implement the source papers' constructions."""

    def _ld_rows(self):
        return list(csv.DictReader(
            (C.DATA / "normalized_linear_decoder_cyclic_points.csv")
            .read_text().splitlines()))

    def test_agc_ld_weights_are_proportional_to_coverage_counts(self):
        """Raviv eq. (4): the linear decoder induces (n/(j d)) * c_k, so the
        mass-1 normalised weights are proportional to the coverage counts."""
        import numpy as np
        A = np.array(C.load_assignment())
        M, K, d = C.M, C.K, C.D
        for r in self._ld_rows():
            j = int(r["j"])
            e = float(r["expected_coefficient_error"])
            vals = []
            for S in itertools.combinations(range(M), j):
                c = A[list(S)].sum(axis=0).astype(float)
                a = c / (j * d)                       # mass 1, support-exact
                self.assertAlmostEqual(float(a.sum()), 1.0, 12)
                self.assertTrue(np.all(a[A[list(S)].sum(axis=0) == 0] == 0.0),
                                "weight on an unavailable block")
                vals.append(float(np.sum((a - np.ones(K) / K) ** 2)))
            self.assertAlmostEqual(float(np.mean(vals)), e, delta=1e-13,
                                   msg=f"AGC-LD j={j}")

    def test_agc_ld_j1_is_one_sixth(self):
        """A single worker recovers 1/d on its own d blocks: error 1/4 - 1/12."""
        self.assertAlmostEqual(float(self._ld_rows()[0]["expected_coefficient_error"]),
                               1.0 / 6.0, 13)

    def test_agc_od_mass_one_and_support_exact(self):
        import numpy as np
        A = np.array(C.load_assignment())
        B = A.astype(float) / C.D
        M, K = C.M, C.K
        for r in csv.DictReader(
                (C.DATA / "normalization_constrained_optimal_decoder_cyclic_points.csv")
                .read_text().splitlines()):
            j = int(r["j"])
            for S in itertools.combinations(range(M), j):
                B_S = B[list(S)]
                u, *_ = np.linalg.lstsq(B_S.T, np.ones(K), rcond=None)
                P1 = B_S.T @ u
                v = P1 / float(np.sum(P1 ** 2))
                self.assertAlmostEqual(float(v.sum()), 1.0, 12)
                cov = A[list(S)].sum(axis=0) > 0
                self.assertTrue(np.all(v[~cov] == 0.0),
                                "decoder has weight on unavailable blocks")

    def test_prgc_admissible_settings_and_disjoint_families(self):
        """Thm. 4 requires r = s+1+beta-n == d AND r | beta; and a disjoint
        family must exist for EVERY size-j subset."""
        M = K = C.M
        d = C.D
        rows = list(csv.DictReader(
            (C.DATA / "normalized_prgc_cyclic_points.csv").read_text().splitlines()))
        self.assertEqual(len(rows), 3)
        seen = []
        for r in rows:
            beta, s, j = int(r["beta"]), int(r["stragglers"]), int(r["j"])
            self.assertEqual(s + 1 + beta - M, d)      # r == d
            self.assertEqual(beta % d, 0)               # r divides beta
            self.assertEqual(j, M - s)
            seen.append((beta, s, j))
            for S in itertools.combinations(range(M), j):
                fam = find_disjoint_family(M, K, d, S, beta // d)
                self.assertIsNotNone(fam, f"no disjoint family for {S}")
                rec = 0
                for w in fam:
                    self.assertEqual(rec & coverage_bits(M, K, d)[w], 0)
                    rec |= coverage_bits(M, K, d)[w]
                self.assertEqual(bin(rec).count("1"), beta)
        self.assertEqual(seen, [(4, 11, 1), (8, 7, 5), (12, 3, 9)])

    def test_prgc_excluded_configs_have_reasons(self):
        rows = list(csv.DictReader(
            (C.DATA / "prgc_excluded_configs.csv").read_text().splitlines()))
        self.assertEqual(len(rows), 9)
        for r in rows:
            self.assertTrue(r["reason"].strip())
            self.assertIn(r["status"], ("admissible_non_comparable", "inadmissible"))


# --------------------------------------------------------------------------- #
class TestFigureDataIntegrity(unittest.TestCase):
    """Invariants the plotted figure must satisfy."""

    def test_point_counts(self):
        def n(p):
            return len(list(csv.DictReader((C.DATA / p).read_text().splitlines())))
        self.assertEqual(n("ct_supported_points.csv"), 9)
        self.assertEqual(n("aa_supported_points.csv"), 13)
        self.assertEqual(n("normalized_linear_decoder_cyclic_points.csv"), 12)
        self.assertEqual(n("normalization_constrained_optimal_decoder_cyclic_points.csv"), 12)
        self.assertEqual(n("normalized_prgc_cyclic_points.csv"), 3)

    def test_benchmarks_never_beat_the_aa_frontier(self):
        """The paper claims both policies dominate every benchmark point."""
        import numpy as np

        def pts(p):
            return sorted((float(r["expected_delay"]), float(r["expected_error"]))
                          for r in csv.DictReader(
                              (C.DATA / p).read_text().splitlines()))

        def hull(p):
            env = []
            for q in sorted(p):
                while len(env) >= 2:
                    a, b = env[-2], env[-1]
                    if (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) <= 0:
                        env.pop()
                    else:
                        break
                env.append(q)
            return env

        ct = hull(pts("ct_supported_points.csv"))
        aa = hull(pts("aa_supported_points.csv"))
        for name in ("normalized_linear_decoder_cyclic_points.csv",
                     "normalization_constrained_optimal_decoder_cyclic_points.csv",
                     "normalized_prgc_cyclic_points.csv"):
            for j, d, e in [(int(r["j"]), float(r["expected_delay"]),
                             float(r["expected_coefficient_error"]))
                            for r in csv.DictReader(
                                (C.DATA / name).read_text().splitlines())]:
                if not (ct[0][0] - 1e-12 <= d <= ct[-1][0] + 1e-12):
                    continue
                ours = min(np.interp(d, [p[0] for p in ct], [p[1] for p in ct]),
                           np.interp(d, [p[0] for p in aa], [p[1] for p in aa]))
                self.assertGreaterEqual(e - ours, -1e-12,
                                        f"{name} j={j} beats the AA/CT frontier")

    def test_aa_strictly_beats_ct_somewhere_but_only_slightly(self):
        """The paper claims a strict but very small AA improvement."""
        import numpy as np

        def pts(p):
            return sorted((float(r["expected_delay"]), float(r["expected_error"]))
                          for r in csv.DictReader(
                              (C.DATA / p).read_text().splitlines()))
        ct, aa = pts("ct_supported_points.csv"), pts("aa_supported_points.csv")
        # AA's extra points lie STRICTLY BETWEEN CT knots, so the improvement is
        # invisible if we only sample at the CT delays; sample the union.
        worst = 0.0
        for d in sorted({p[0] for p in ct} | {p[0] for p in aa}):
            c = np.interp(d, [p[0] for p in ct], [p[1] for p in ct])
            a = np.interp(d, [p[0] for p in aa], [p[1] for p in aa])
            if c > 0:
                worst = max(worst, (c - a) / c)
        self.assertGreater(worst, 0.0, "AA never improves on CT")
        self.assertLess(worst, 0.02, f"AA improvement {worst:.2%} is not 'very small'")


if __name__ == "__main__":
    if not ENGINE.exists():
        print(f"engine not built at {ENGINE}; run `bash reproduce.sh` first",
              file=sys.stderr)
        raise SystemExit(2)
    unittest.main(verbosity=2)