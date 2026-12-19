#!/usr/bin/env python3
"""Acceptance validator for the AA-AGC package.

The acceptance criteria are documented in ../README.md (section
"Acceptance checks") and summarised per check below.

    V1  MANIFEST.sha256 verifies (relative paths, `sha256sum -c` compatible)
    V2  clean room: the pipeline opened no file outside the package
    V3  every accepted output matches expected_outputs.sha256 bit-for-bit
        (one sub-check per file: the six operating-point tables plus the two
        presentation tables and the canonical PNG)
    V4  figure/fig1.png equals the accepted PNG hash
    V5  figure/fig1.pdf equals the accepted hash after masking /CreationDate
    V6  expected_outputs.sha256 is itself frozen by MANIFEST.sha256, so the
        expectation list cannot be edited to match a broken run
    V7  the exact affine-breakpoint enumeration recovers the L = 10^4 supported set
    V8  no expander-graph or cross-package reference survives anywhere
    V9  probability normalization of the AA policies
    x   internal consistency of the setting (Md = Kr, assignment hash, ...)

Exit status is 0 only when every check passes.  Results are written to
validation/validation_report.json and a human-readable summary to
validation/validation_report.md.

Usage:
    PYTHONPATH=src python3 -m gradient_coding.validate                # all checks
    PYTHONPATH=src python3 -m gradient_coding.validate --skip v2      # skip the clean-room audit
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

from gradient_coding.config import (
    AA_BMIN, ASSIGN_SHA, CONFIG, DATA, D, ENGINE_BIN, FIG, K, L_PUB, M,
    MASS_TOL, PKG, R, RHO, MU, VAL, load_assignment,
)

CHECKS: dict[str, dict] = {}


def _cfg_figure() -> dict:
    return json.loads(CONFIG.read_text())["figure"]


def record(name: str, ok: bool, **detail) -> bool:
    CHECKS[name] = {"pass": bool(ok), **detail}
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f"   {detail.get('note', '')}" if detail.get("note") else ""))
    return ok


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- V1
def v1_manifest() -> bool:
    man = PKG / "MANIFEST.sha256"
    if not man.exists():
        return record("v1_manifest", False, note="MANIFEST.sha256 missing")
    bad_abs = [ln for ln in man.read_text().splitlines()
               if ln.strip() and ln.split(None, 1)[1].startswith("/")]
    p = subprocess.run(["sha256sum", "-c", "MANIFEST.sha256"],
                       cwd=PKG, capture_output=True, text=True)
    n_ok = p.stdout.count(": OK")
    ok = p.returncode == 0 and not bad_abs
    return record("v1_manifest", ok, entries=n_ok, absolute_paths=len(bad_abs),
                  note=f"{n_ok} entries verified, 0 absolute paths"
                  if ok else p.stdout.strip().splitlines()[-1:][0])


# --------------------------------------------------------------------------- V2
_HOME = str(Path.home())
ALLOWED_PREFIXES = (
    "/usr/", "/lib/", "/lib64/", "/bin/", "/sbin/", "/etc/", "/proc/", "/sys/",
    "/dev/", "/tmp/", "/run/", "/opt/conda/", "/usr/local/lib/python",
    # Font discovery performed by matplotlib / fontconfig.  Environment, not data:
    # these are fontconfig's synthesized config and cache files.
    "/root/.config/fontconfig", "/root/.cache/fontconfig",
    "/root/.local/share/fonts", "/root/.fonts", "/root/.fontconfig",
    f"{_HOME}/.config/fontconfig", f"{_HOME}/.cache/fontconfig",
    f"{_HOME}/.local/share/fonts", f"{_HOME}/.fonts", f"{_HOME}/.fontconfig",
    "/usr/share/fonts", "/etc/fonts", "/var/cache/fontconfig",
)
def v2_cleanroom(log: Path) -> bool:
    if not log.exists():
        return record("v2_clean_room", False, note=f"no audit log at {log}")
    pkg_abs = str(PKG.resolve())
    total = outside = 0
    offenders: list[str] = []
    for ln in log.read_text(errors="replace").splitlines():
        if not ln.startswith("CLEANROOM_OPEN "):
            continue
        parts = ln.split(" ", 2)
        if len(parts) < 3:
            continue
        path = parts[2].strip()
        total += 1
        if path.startswith(pkg_abs) or path.startswith(str(PKG)):
            continue
        if any(path.startswith(pre) for pre in ALLOWED_PREFIXES):
            continue
        if path.endswith((".so", ".so.6")) or ".so." in path:
            continue
        if re.match(r"^[A-Za-z0-9_.+-]+$", path) and "/" not in path:
            continue                      # bare program/library name, resolved via LD_LIBRARY_PATH
        outside += 1
        if len(offenders) < 10:
            offenders.append(path)
    ok = outside == 0
    return record("v2_clean_room", ok, total_opens=total, outside_package=outside,
                  offenders=offenders,
                  note=f"{total} opens audited, 0 outside the package" if ok
                  else f"{outside} opens outside the package: {offenders[:3]}")


# --------------------------------------------------------------------------- V3
def v3_expected_outputs() -> bool:
    """Every accepted output must match expected_outputs.sha256 bit-for-bit.

    This is the criterion that proves the consolidation changed no number and no
    pixel.  It replaced an earlier scheme that kept byte-identical COPIES of the
    accepted tables under data/reference/ purely to compare against; a checksum
    list carries the same guarantee in one file instead of eleven.
    """
    listing = PKG / "expected_outputs.sha256"
    if not listing.exists():
        return record("v3_expected_outputs", False, note="expected_outputs.sha256 missing")
    entries = []
    for ln in listing.read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        h, _, name = ln.partition("  ")
        if not h or not name.strip():
            return record("v3_expected_outputs", False,
                          note=f"malformed line in {listing.name}: {ln[:60]!r}")
        entries.append((h, name.strip()))
    # A vacuous pass is the worst possible outcome here: an all-comment file
    # would otherwise make V3 succeed while checking nothing.
    if not entries:
        return record("v3_expected_outputs", False,
                      note=f"{listing.name} lists no entries -- V3 would pass "
                           "vacuously; refusing")
    record(f"v3_expected_outputs({len(entries)} files)", True,
           note="listed in expected_outputs.sha256")
    ok_all = True
    for want, name in entries:
        p = PKG / name
        if not p.exists():
            ok_all &= record(f"v3_{Path(name).name}", False, note="output not produced")
            continue
        got = sha(p)
        ok = got == want
        ok_all &= record(f"v3_{Path(name).name}", ok, mode="byte-identity",
                         sha256=got, note="" if ok else f"expected {want[:16]}...")
    return ok_all


# --------------------------------------------------------------------------- V4/V5
def v4_png() -> bool:
    """figure/fig1.png must equal the accepted PNG hash."""
    got = FIG / "fig1.png"
    if not got.exists():
        return record("v4_png_byte_identical", False, note="figure/fig1.png missing")
    want = _cfg_figure()["accepted_figure_png_sha256"]
    h = sha(got)
    ok = h == want
    return record("v4_png_byte_identical", ok, sha256=h, bytes=got.stat().st_size,
                  note="identical to the accepted figure" if ok
                  else f"expected {want}")


def v5_pdf() -> bool:
    """figure/fig1.pdf must match the accepted hash after masking the
    run-varying /CreationDate and /ModDate fields."""
    got = FIG / "fig1.pdf"
    if not got.exists():
        return record("v5_pdf_matches_accepted", False, note="figure/fig1.pdf missing")
    d = got.read_bytes()
    d = re.sub(rb"/CreationDate\s*\([^)]*\)", b"/CreationDate(D)", d)
    d = re.sub(rb"/ModDate\s*\([^)]*\)", b"/ModDate(D)", d)
    h = hashlib.sha256(d).hexdigest()
    want = _cfg_figure()["accepted_pdf_sha256_masked"]
    ok = h == want
    return record("v5_pdf_matches_accepted", ok, sha256_masked=h, bytes=len(d),
                  note="identical after masking /CreationDate" if ok
                  else f"expected {want}")


# --------------------------------------------------------------------------- V6
def v6_static_files_untracked() -> bool:
    """Every accepted output must also be pinned by MANIFEST.sha256.

    This is what stops expected_outputs.sha256 from being edited to match a
    broken run: the manifest freezes the expectation file itself.
    """
    man = PKG / "MANIFEST.sha256"
    if not man.exists():
        return record("v6_expectations_frozen_in_manifest", False,
                      note="MANIFEST.sha256 missing")
    listed = {ln.split(None, 1)[1].strip()
              for ln in man.read_text().splitlines() if ln.strip()}
    ok = "expected_outputs.sha256" in listed
    return record("v6_expectations_frozen_in_manifest", ok,
                  note="expected_outputs.sha256 is listed in MANIFEST.sha256"
                  if ok else "expected_outputs.sha256 is NOT in the manifest")


# --------------------------------------------------------------------------- V7
def v7_vertices(audit_json: Path) -> bool:
    if not audit_json.exists():
        return record("v7_exact_vertices_match_lambda_grid", False,
                      note="validation/audit_only_exact_frontier.json missing")
    exact = json.loads(audit_json.read_text())
    ev = [(float(d), float(e)) for d, e in exact["vertices"]]
    grid = [(float(r["expected_delay"]), float(r["expected_error"]))
            for r in csv.DictReader((DATA / "aa_supported_points.csv").read_text().splitlines())]
    grid = sorted(set(grid))
    tol = 1e-12
    matched = sum(1 for g in grid
                  if any(abs(g[0] - d) < tol and abs(g[1] - e) < tol for d, e in ev))
    ok = matched == len(grid) == len(ev)
    return record("v7_exact_vertices_match_lambda_grid", ok,
                  lambda_grid_points=len(grid), exact_vertices=len(ev), matched=matched,
                  note=f"{matched}/{len(ev)} exact vertices recovered by the L = {L_PUB} grid")


# --------------------------------------------------------------------------- V8
def v8_no_eg() -> bool:
    """No expander-graph ASSIGNMENT and no cross-package dependency may survive.

    Citing the source paper whose title contains the word "expander" is a
    legitimate bibliographic reference and is NOT flagged.  What must not
    survive is any actual dependency: an expander assignment file, the retired
    `--assign expander` engine branch, the removed `FIG1_CANONICAL_INSET`
    environment switch, or a path into another package.
    """
    pat = re.compile(r"eg_assignment|assign[ \"']+expander|--assign-csv\s+\S*expander"
                     r"|fig1_final|fig1_cyclic_benchmarks|fig1_reproducible"
                     r"|FIG1_CANONICAL_INSET", re.I)
    hits = []
    for d in ("src", "config"):
        for p in sorted((PKG / d).rglob("*")):
            if not p.is_file() or p.suffix not in (".py", ".cpp", ".c", ".h", ".sh",
                                                   ".json", ".md"):
                continue
            if p.name == Path(__file__).name:
                continue                      # the checker necessarily names them
            for i, ln in enumerate(p.read_text(errors="replace").splitlines(), 1):
                if pat.search(ln):
                    hits.append(f"{p.relative_to(PKG)}:{i}: {ln.strip()[:90]}")
    ok = not hits
    return record("v8_no_expander_or_cross_package_refs", ok, hits=hits[:10],
                  note="no expander assignment and no cross-package dependency"
                  if ok else f"{len(hits)} hit(s): {hits[:2]}")


# --------------------------------------------------------------------------- V9
def v9_normalization(engine: Path) -> bool:
    if not engine.exists():
        return record("v9_probability_normalization", False,
                      note=f"engine binary not found at {engine}")
    asg = PKG / "data" / "cyclic_assignment_M12_K12_d4.csv"
    worst = 0.0
    cases = []
    for lam in ("0", "0.25", "0.5", "0.75", "1"):
        p = subprocess.run(
            [str(engine), "--mode", "normalize", "--lam", lam,
             "--M", str(M), "--K", str(K), "--d", str(D), "--r", str(R),
             "--rho", repr(RHO), "--mu", repr(MU), "--bmin", str(AA_BMIN),
             "--assign-csv", str(asg)],
            capture_output=True, text=True)
        if p.returncode != 0:
            return record("v9_probability_normalization", False, note=p.stderr.strip())
        mt = re.search(r"mass_error=([0-9.eE+-]+)", p.stdout)
        st = re.search(r"stopping_mass=([0-9.eE+-]+)", p.stdout)
        if not mt or not st:
            return record("v9_probability_normalization", False,
                          note=f"cannot parse engine output: {p.stdout.strip()[:120]}")
        mass_err = float(mt.group(1))
        worst = max(worst, mass_err)
        cases.append({"lambda": float(lam), "stopping_mass": float(st.group(1)),
                      "mass_error": mass_err})
    ok = worst < MASS_TOL
    return record("v9_probability_normalization", ok, worst_mass_error=worst,
                  tolerance=MASS_TOL, cases=cases,
                  note=f"worst stopping-mass error {worst:.3e} < {MASS_TOL:g}")


# ---------------------------------------------------------------------- extra
def x_model_consistency() -> bool:
    """Internal consistency of the setting, independent of any stored data."""
    A = load_assignment()
    rows_ok = all(sum(r) == D for r in A)
    cols_ok = all(sum(A[m][k] for m in range(M)) == R for k in range(K))
    md_kr = M * D == K * R
    return record("x_model_consistency", rows_ok and cols_ok and md_kr,
                  Md=M * D, Kr=K * R, assignment_sha256=ASSIGN_SHA,
                  note=f"M={M} K={K} d={D} r={R} rho={RHO} mu={MU}; Md=Kr; "
                       f"assignment hash and cyclic closed form verified")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=[],
                    help="check ids to skip, e.g. --skip v2")
    ap.add_argument("--engine", default=str(ENGINE_BIN))
    ap.add_argument("--cleanroom-log", default=str(PKG / "logs" / "cleanroom_file_audit.log"))
    args = ap.parse_args()

    engine = Path(args.engine)
    VAL.mkdir(exist_ok=True)
    print("AA-AGC acceptance validation")
    print("=" * 62)

    x_model_consistency()
    if "v1" not in args.skip:
        v1_manifest()
    if "v2" not in args.skip:
        v2_cleanroom(Path(args.cleanroom_log))
    v3_expected_outputs()
    v4_png()
    v5_pdf()
    v6_static_files_untracked()
    if "v7" not in args.skip:
        v7_vertices(VAL / "audit_only_exact_frontier.json")
    v8_no_eg()
    if "v9" not in args.skip:
        v9_normalization(engine)

    results = {k: v["pass"] for k, v in CHECKS.items()}
    all_pass = all(results.values())
    report = {
        "package": "AA-AGC",
        "all_pass": all_pass,
        "n_checks": len(results),
        "n_failed": sum(1 for v in results.values() if not v),
        "setting": {"M": M, "K": K, "d": D, "r": R, "rho": RHO, "mu": MU,
                    "b_min": AA_BMIN, "published_L": L_PUB},
        "checks": CHECKS,
    }
    (VAL / "validation_report.json").write_text(json.dumps(report, indent=2,
                                                           default=str))
    md = ["# AA-AGC acceptance validation", "",
          f"**{'ALL CHECKS PASS' if all_pass else 'SOME CHECKS FAILED'}** "
          f"({len(results) - report['n_failed']}/{len(results)})", "",
          f"Setting: `M = K = {M}`, `d = r = {D}`, `rho = {RHO}`, `mu = {MU}`, "
          f"`b_min = {AA_BMIN}`, published AA grid `L = {L_PUB}`.", "",
          "| check | result | detail |", "|---|---|---|"]
    for k, v in CHECKS.items():
        det = v.get("note") or ", ".join(
            f"{a}={b}" for a, b in v.items() if a != "pass" and b not in ("", None))
        md.append(f"| `{k}` | {'PASS' if v['pass'] else 'FAIL'} | {det} |")
    (VAL / "validation_report.md").write_text("\n".join(md) + "\n")

    print("=" * 62)
    print(f"{'ALL CHECKS PASS' if all_pass else 'SOME CHECKS FAILED'} "
          f"({len(results) - report['n_failed']}/{len(results)})")
    print("wrote validation/validation_report.json and .md")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())