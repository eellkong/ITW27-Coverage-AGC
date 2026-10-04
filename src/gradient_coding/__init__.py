"""Coverage- and assignment-aware approximate gradient coding.

Reference implementation for the numerical results of *Coverage- and
Assignment-Aware Approximate Gradient Coding: Optimal Error--Delay Tradeoffs*.

Layout
------
``config``        parameters, paths and numeric helpers; loads ``config/fig1_config.json``
``benchmarks``    the three published constructions this work is compared against
                  (``raviv_agc`` = AGC-LD/AGC-OD, ``sarmasarkar_prgc`` = PR-GC)
``engine``        the CT + AA solver (``src/engine/bellman_dp.cpp``)
``figure``        renders Figure 1
``validate``      the acceptance checks

The two policies that constitute the paper's contribution -- coverage-triggered
(CT) stopping and assignment-aware (AA) stopping -- are both solved exactly by the
C++ engine; ``reproduce.sh`` drives it through :mod:`gradient_coding.build_operating_points`.

Running
-------
Every module is an entry point and expects ``src`` on the import path::

    PYTHONPATH=src python3 -m gradient_coding.validate
"""

__version__ = "1.0.0"