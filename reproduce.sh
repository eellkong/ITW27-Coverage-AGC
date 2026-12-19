#!/usr/bin/env bash
# =============================================================================
# reproduce.sh — one-command, self-contained reproduction of the cyclic Figure 1
# =============================================================================
# Pipeline:  compile -> solve -> benchmarks -> build -> plot -> tests -> validate
#
# The package reads NOTHING outside its own directory.  This is enforced, not
# merely asserted: the Python stages run under an LD_PRELOAD shim
# (src/audit/cleanroom_audit.c) that logs every open()/openat()/fopen()/access()
# path, and acceptance check V2 fails if any path outside the package and
# outside the interpreter/system directories was touched.
#
# Every accepted output is pinned by SHA-256 in expected_outputs.sha256; the
# accepted figure hashes live in config/fig1_config.json.  Nothing outside the
# package is read, and no previously accepted artefact is kept as a second copy.
#
#   bash reproduce.sh              full pipeline + tests + validation
#   bash reproduce.sh --no-audit   skip the LD_PRELOAD clean-room audit
#   bash reproduce.sh --diagnostics  also write data/diagnostics/ (large, on demand)
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PKG="$HERE"

USE_AUDIT=1
DIAG_FLAG=""
for arg in "$@"; do
    case "$arg" in
        --no-audit) USE_AUDIT=0 ;;
        --diagnostics) DIAG_FLAG="--diagnostics" ;;
        *) echo "usage: bash reproduce.sh [--no-audit] [--diagnostics]" >&2; exit 2 ;;
    esac
done

export PYTHONPATH="$PKG/src${PYTHONPATH:+:$PYTHONPATH}"

read -r M K D R RHO MU BMIN L_PUB ASG < <(python3 - <<'PY'
import json
c = json.load(open("config/fig1_config.json"))
s, aa, asg = c["system"], c["assignment_aware"], c["assignment"]
print(s["M"], s["K"], s["d"], s["r"], s["rho"], s["mu"], s["b_min"],
      aa["published_L"], asg["file"])
PY
)
ENGINE="logs/bellman_dp"

step() { printf '\n=== %s ===\n' "$1"; }
die()  { printf 'FAIL: %s\n' "$1" >&2; exit 1; }

# ---------------------------------------------------------------- dependencies
step "0/8  dependency check"
command -v g++      >/dev/null 2>&1 || die "g++ not found"
command -v python3  >/dev/null 2>&1 || die "python3 not found"
command -v sha256sum >/dev/null 2>&1 || die "sha256sum not found"
python3 -c "import numpy, matplotlib" 2>/dev/null || die "numpy and matplotlib are required"
mkdir -p logs data figure validation
echo "  g++      : $(g++ --version | head -1)"
echo "  python3  : $(python3 --version)  numpy $(python3 -c 'import numpy;print(numpy.__version__)')  matplotlib $(python3 -c 'import matplotlib;print(matplotlib.__version__)')"

# ------------------------------------------------------------------- audit shim
AUDIT_ENV=()
if [ "$USE_AUDIT" = "1" ]; then
    step "0b/8 build the clean-room audit shim"
    g++ -O2 -fPIC -shared -std=c++17 src/audit/cleanroom_audit.c -o logs/cleanroom_audit.so -ldl \
        || die "cannot build the clean-room audit shim"
    rm -f logs/cleanroom_file_audit.log
    AUDIT_ENV=(env "LD_PRELOAD=$PKG/logs/cleanroom_audit.so"
               "CLEANROOM_LOG=$PKG/logs/cleanroom_file_audit.log"
               "MPLCONFIGDIR=$PKG/logs/mplconfig")
    echo "  built logs/cleanroom_audit.so; opens will be logged to logs/cleanroom_file_audit.log"
else
    step "0b/7 clean-room audit SKIPPED (--no-audit); acceptance check V2 will be skipped"
fi

# ----------------------------------------------------------------- 1. compile
step "1/8  compile the CT/AA engine"
g++ -O3 -march=native -std=c++17 src/engine/bellman_dp.cpp -o "$ENGINE" \
    || die "engine compilation failed"
echo "  built $ENGINE  (flags: -O3 -march=native -std=c++17)"

ENG=("$ENGINE" --M "$M" --K "$K" --d "$D" --r "$R" --rho "$RHO" --mu "$MU"
     --bmin "$BMIN" --assign-csv "$ASG")

# ------------------------------------------------------- 2. CT and AA solving
step "2/8  solve coverage-triggered (CT) and assignment-aware (AA)"
"${ENG[@]}" --mode coverage --out data/cr_points_cyclic.csv
"${ENG[@]}" --mode gridpoints --scanL "$L_PUB" --out data/aa_points_cyclic.csv
echo "  CT thresholds : b = $BMIN..$K   (9 deterministic points)"
echo "  AA lambda grid: lambda_q = q/L, L = $L_PUB"

step "2b/8 exact affine-breakpoint enumeration (audit reference for V7)"
"${ENG[@]}" --mode vertices-json --out validation/audit_only_exact_frontier.json

# ------------------------------------------------------------- 3. benchmarks
step "3/8  solve the three benchmarks (AGC-LD, AGC-OD, PR-GC)"
"${AUDIT_ENV[@]}" python3 -m gradient_coding.benchmarks.raviv_agc ${DIAG_FLAG:+$DIAG_FLAG}
"${AUDIT_ENV[@]}" python3 -m gradient_coding.benchmarks.sarmasarkar_prgc ${DIAG_FLAG:+$DIAG_FLAG}
[ -n "$DIAG_FLAG" ] && echo "  (--diagnostics: wrote data/diagnostics/, not in MANIFEST)"

# ------------------------------------------------------------------- 4. build
step "4/8  build the supported-point tables"
python3 -m gradient_coding.build_operating_points
python3 -m gradient_coding.combine_benchmark_tables

# --------------------------------------------------------------------- 5. plot
step "5/8  render the figure"
"${AUDIT_ENV[@]}" python3 -m gradient_coding.figure

# ---------------------------------------------------------------- 6. manifest
step "6/8  regenerate MANIFEST.sha256 (static files only)"
python3 - <<'PY'
import hashlib, os
from pathlib import Path
PKG = Path.cwd()
# expected_outputs.sha256 is deliberately INCLUDED: it is the acceptance oracle,
# so freezing it in the manifest is what stops it from being edited to match a
# broken run (acceptance check V6).  data/diagnostics/ is excluded because it is
# opt-in via --diagnostics and is never validated.
SKIP_DIRS = {"logs", "__pycache__", ".git", ".ipynb_checkpoints"}
SKIP_FILES = {"MANIFEST.sha256", "validation_report.json", "validation_report.md",
              "audit_only_exact_frontier.json"}
GENERATED_TOP = {"figure"}
rows = []
for root, dirs, files in os.walk(PKG):
    rel = Path(root).relative_to(PKG)
    dirs[:] = [d for d in dirs if d not in SKIP_DIRS and d != ".ipynb_checkpoints"]
    if rel.parts and rel.parts[0] in GENERATED_TOP:
        continue
    if rel.parts and rel.parts[0] == "data" and "diagnostics" in rel.parts:
        continue
    if rel.parts and rel.parts[0] == "validation":
        continue
    for f in sorted(files):
        if f in SKIP_FILES or f.endswith(".pyc"):
            continue
        p = Path(root) / f
        rows.append((hashlib.sha256(p.read_bytes()).hexdigest(),
                     str(p.relative_to(PKG))))
rows.sort(key=lambda t: t[1])
(PKG / "MANIFEST.sha256").write_text(
    "".join(f"{h}  {n}\n" for h, n in rows))
print(f"  wrote MANIFEST.sha256 with {len(rows)} entries (relative paths)")
PY
sha256sum -c MANIFEST.sha256 >/dev/null || die "MANIFEST.sha256 does not verify"
echo "  sha256sum -c MANIFEST.sha256 : OK"

# ------------------------------------------------------------------- 7. tests
step "7/8  independent test suite"
PYTHONPATH="$PKG/src" python3 -m unittest discover -s tests 2>&1 | tail -4

# --------------------------------------------------------------- 8. validation
step "8/8  acceptance validation"
if [ "$USE_AUDIT" = "1" ]; then
    python3 -m gradient_coding.validate --engine "$ENGINE" \
        --cleanroom-log logs/cleanroom_file_audit.log
else
    python3 -m gradient_coding.validate --skip v2 --engine "$ENGINE"
fi

printf '\nreproduction finished: OK\n'
printf 'canonical figure: %s/figure/fig1.pdf and figure/fig1.png\n' "$PKG"
printf 'validation      : %s/validation/validation_report.md\n' "$PKG"