# Reproduction code for Figure 1

> **Paper status:** Official reproduction code for *"Coverage-Driven Error–Delay Optimization in Approximate Gradient Coding"*, accepted to the **IEEE Information Theory Workshop (ITW 2027)** *(camera-ready in preparation)*.

![Figure 1](figure/fig1.png)

Everything in the figure is recomputed from scratch — the two proposed stopping
policies and the three published constructions they are compared against.
Nothing is read from a stored result. The model, the algorithms and the notation
are in the paper; this README only says how to run the code and how to check it.

## Run

```bash
python3 -m pip install -r requirements.txt    # numpy, matplotlib
bash reproduce.sh                             # 7-10 s, exits non-zero on any failure
```

Needs `g++` (C++17) and `python3 >= 3.11`. Installation is optional —
`reproduce.sh` sets `PYTHONPATH` itself. Output: `figure/fig1.{pdf,png}`.

## Verify

```bash
sha256sum -c expected_outputs.sha256   # the nine accepted outputs, bit-for-bit
sha256sum figure/fig1.png              # 1a97657ae281838f04be536cb6018c9153ca0b6cda04bc253d27c598eb6bc23a
PYTHONPATH=src python3 -m unittest discover -s tests
```

`reproduce.sh` ends with 19 acceptance checks and reports the outcome in
`validation/validation_report.md`. One of them (`v2_clean_room`) injects an
`LD_PRELOAD` shim that logs every file the pipeline opens and fails if anything
outside this directory was read; `--no-audit` disables it.

The `unittest` line is the one that matters scientifically. `tests/reference_ct.py`
is a **separately written, exact-arithmetic** implementation of the stopping
problem — forward probability propagation in rationals, against the engine's
backward dynamic program. The other checks only confirm you obtained the same
numbers this repository was frozen with.

## Layout

```
src/engine/bellman_dp.cpp        the CT and AA solver (exact 2^M-state DP)
src/gradient_coding/
    config.py                    every parameter, from config/fig1_config.json
    benchmarks/                  the three compared constructions, re-implemented
    build_operating_points.py    solver output -> supported-point tables
    figure.py                    renders the figure
    validate.py                  the acceptance checks
src/audit/cleanroom_audit.c      open() logger for the clean-room check
tests/                           independent reference + 19 tests
config/                          the single source of truth for all parameters
data/                            the frozen assignment, and generated tables
expected_outputs.sha256          accepted hashes (the acceptance oracle)
```

Each of `data/*.csv` is produced by the pipeline; `data/cyclic_assignment_M12_K12_d4.csv`
is the only input.

## Provenance

Licensed under the [Apache License 2.0](LICENSE).

The stopping policies, solver, pipeline and tests are the work of this paper.
The three compared constructions in `src/gradient_coding/benchmarks/` are
**re-implementations from the mathematics in published papers** — no code, text
or figure was copied from either source, and each module cites the section or
theorem it implements. Full bibliographic detail, and an explicit statement that
the Apache licence does not extend to the original authors of those
constructions, is in [NOTICE](NOTICE) — together with a note on why the
PR-GC series contributes only the three operating points its source
construction admits under this setting.

## Citation

```bibtex
@inproceedings{itw2027_coverage_agc,
  title     = {Coverage-Driven Error--Delay Optimization in Approximate Gradient Coding},
  booktitle = {Proc. IEEE Information Theory Workshop (ITW)},
  year      = {2027},
  note      = {To appear}
}
```
