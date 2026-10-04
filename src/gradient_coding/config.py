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
SRC = Path(__file__).resolve().parent.parent
#: ``<repo>`` -- the package root
PKG = SRC.parent

CONFIG = PKG / "config" / "fig1_config.json"
DATA = PKG / "data"
FIG = PKG / "figure"
VAL = PKG / "validation"
LOGS = PKG / "logs"
EXPECTED = PKG / "expected_outputs.sha256"
ENGINE_SRC = SRC / "engine" / "bellman_dp.cpp"
AUDIT_SRC = SRC / "audit" / "cleanroom_audit.c"
ENGINE_BIN = LOGS / "bellman_dp"

_CFG = json.loads(CONFIG.read_text())

# ---- system parameters -------------------------------------------------------
SYS = _CFG["system"]
M = int(SYS["M"])
K = int(SYS["K"])
D = int(SYS["d"])
R = int(SYS["r"])
RHO = float(SYS["rho"])
MU = float(SYS["mu"])
BMIN = int(SYS["b_min"])

# ---- assignment --------------------------------------------------------------
ASSIGN_CSV = PKG / _CFG["assignment"]["file"]
ASSIGN_SHA = _CFG["assignment"]["sha256"]

# ---- construction parameters -------------------------------------------------
CT = _CFG["coverage_triggered"]
AA = _CFG["assignment_aware"]
L_PUB = int(AA["published_L"])
L_VALIDATION = [int(x) for x in AA["validation_only_L"]]
AA_BMIN = int(AA["b_min_for_aa"])

# ---- figure ------------------------------------------------------------------
FIGR = _CFG["figure"]
FIGSIZE = tuple(FIGR["figure_size_inches"])
DPI = int(FIGR["dpi"])
INSET_RECT = list(FIGR["inset_axes_rect"])
INSET_XPAD = float(FIGR["inset_padding"]["x_fraction_of_interval"])
INSET_YPAD = float(FIGR["inset_padding"]["y_fraction_of_span"])

# ---- tolerances --------------------------------------------------------------
TOL = _CFG["tolerances"]
ZERO_TOL = float(_CFG["benchmarks"]["zero_tolerance"])
MASS_TOL = float(TOL["probability_mass_error"])
VERTEX_TOL = float(TOL["vertex_match_abs"])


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
    print(f"AA grid      : lambda_q = q/L, L = {L_PUB} "
          f"(step {1 / L_PUB:g}); validation only {L_VALIDATION}")
    print(f"assignment   : {ASSIGN_CSV.relative_to(PKG)}  sha256 OK, cyclic closed form OK")
    print(f"E[tau_1]     : {expected_delay(1):.17g}")
    print(f"E[tau_{M}]     : {expected_delay(M):.17g}")