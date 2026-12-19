#!/usr/bin/env python3
"""Configuration, paths and numeric helpers -- the single place any of them is defined.

Every module in this package resolves its paths and parameters through here, so
``config/fig1_config.json`` is the one source of truth and no module can silently
fall back to a hard-coded value or to a path outside the repository.

Nothing here depends on the repository directory *name*: all paths derive from
``__file__``, so the checkout can be renamed freely.

Usage (from a checkout, no installation required)::

    PYTHONPATH=src python3 -m gradient_coding.config
"""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

#: ``<repo>/src``
_SRC = Path(__file__).resolve().parent.parent
#: ``<repo>`` -- the package root
PKG = _SRC.parent

CONFIG = PKG / "config" / "fig1_config.json"
DATA = PKG / "data"
FIG = PKG / "figure"
VAL = PKG / "validation"
_LOGS = PKG / "logs"
ENGINE_BIN = _LOGS / "bellman_dp"

_CFG = json.loads(CONFIG.read_text())

# ---- system parameters -------------------------------------------------------
_SYS = _CFG["system"]
M = int(_SYS["M"])
K = int(_SYS["K"])
D = int(_SYS["d"])
R = int(_SYS["r"])
RHO = float(_SYS["rho"])
MU = float(_SYS["mu"])
BMIN = int(_SYS["b_min"])

# ---- assignment --------------------------------------------------------------
ASSIGN_CSV = PKG / _CFG["assignment"]["file"]
ASSIGN_SHA = _CFG["assignment"]["sha256"]

# ---- construction parameters -------------------------------------------------
_AA = _CFG["assignment_aware"]
L_PUB = int(_AA["published_L"])
AA_BMIN = int(_AA["b_min_for_aa"])

# ---- figure ------------------------------------------------------------------
_FIGR = _CFG["figure"]
FIGSIZE = tuple(_FIGR["figure_size_inches"])
DPI = int(_FIGR["dpi"])
INSET_RECT = list(_FIGR["inset_axes_rect"])
INSET_XPAD = float(_FIGR["inset_padding"]["x_fraction_of_interval"])
INSET_YPAD = float(_FIGR["inset_padding"]["y_fraction_of_span"])

# ---- tolerances --------------------------------------------------------------
_TOL = _CFG["tolerances"]
ZERO_TOL = float(_CFG["benchmarks"]["zero_tolerance"])
MASS_TOL = float(_TOL["probability_mass_error"])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def harmonic(n: int) -> float:
    """H_n accumulated in float64, bit-compatible with the accepted figure.

    Deliberately NOT computed in exact rational arithmetic.  The frozen
    reference data were produced with `float(np.sum(1.0/np.arange(1, n + 1)))`,
    which differs from the exactly-rounded value by 1 ulp for several n.  Since
    acceptance criterion V3 is bit-identity with the accepted data, the same
    float accumulation order is reproduced here.  `harmonic_exact` below gives
    the exactly-rounded value for reference and for the validation report.
    """
    return float(sum(1.0 / i for i in range(1, n + 1)))


def harmonic_exact(n: int) -> Fraction:
    """Exactly-rounded H_n, for validation/reporting only."""
    return sum(Fraction(1, i) for i in range(1, n + 1))


_HM = harmonic(M)


def expected_delay(j: int) -> float:
    """E[tau_j] = rho + (H_M - H_{M-j})/mu, with rho counted exactly once."""
    return RHO + (_HM - harmonic(M - j)) / MU


def lower_hull(points) -> list[tuple[float, float]]:
    """Lower convex hull of (delay, error) points, left to right.

    A cross product <= 0 pops the middle point so only strictly convex
    (supported) corners survive.
    """
    pts = sorted((float(d), float(e)) for d, e in points)
    env: list[tuple[float, float]] = []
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


def coverage_matrix() -> list[list[int]]:
    """The consecutive cyclic assignment A (M x K), from the closed form."""
    return [[1 if (k - m) % K < D else 0 for k in range(K)] for m in range(M)]


def load_assignment() -> "list[list[int]]":
    """Read the frozen assignment matrix and verify it against the closed form.

    This is the single entry point every solver uses, so the assignment file is
    never decorative: a corrupted or substituted file fails here.
    """
    got = sha256(ASSIGN_CSV)
    if got != ASSIGN_SHA:
        raise SystemExit(
            f"assignment SHA-256 mismatch for {ASSIGN_CSV}\n"
            f"  expected {ASSIGN_SHA}\n  got      {got}"
        )
    rows = [
        [int(v) for v in line.split(",")]
        for line in ASSIGN_CSV.read_text().strip().splitlines()
    ]
    if len(rows) != M or any(len(r) != K for r in rows):
        raise SystemExit(f"assignment must be {M}x{K}, got {len(rows)} rows")
    want = coverage_matrix()
    if rows != want:
        raise SystemExit(
            "assignment file does not match the consecutive cyclic closed form "
            f"(worker m covers blocks {{m..m+{D-1}}} mod {K})"
        )
    for m, r in enumerate(rows):
        if sum(r) != D:
            raise SystemExit(f"row {m} has {sum(r)} blocks, expected d={D}")
    for k in range(K):
        s = sum(rows[m][k] for m in range(M))
        if s != R:
            raise SystemExit(f"column {k} has {s} replicas, expected r={R}")
    return rows


if __name__ == "__main__":
    # Self-check: print the resolved configuration and verify the assignment.
    load_assignment()
    print(f"package      : {PKG.name}")
    print(f"config       : {CONFIG.relative_to(PKG)}")
    print(f"M, K         : {M}, {K}")
    print(f"d, r         : {D}, {R}   (Md = {M * D}, Kr = {K * R})")
    print(f"rho, mu      : {RHO}, {MU}")
    print(f"b_min        : {BMIN}  (CT thresholds b = {BMIN}..{K}; AA b_min = {AA_BMIN})")
    print(f"AA grid      : lambda_q = q/L, L = {L_PUB} (step {1 / L_PUB:g})")
    print(f"assignment   : {ASSIGN_CSV.relative_to(PKG)}  sha256 OK, cyclic closed form OK")
    print(f"E[tau_1]     : {expected_delay(1):.17g}")
    print(f"E[tau_{M}]     : {expected_delay(M):.17g}")