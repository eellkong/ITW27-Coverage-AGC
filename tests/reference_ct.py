"""An INDEPENDENT reference implementation of coverage-triggered stopping.

This exists so that the C++ engine can be checked against something that shares
no code with it.  The engine solves a **backward** dynamic program over the
completed-worker lattice; this module performs **forward** propagation of the
probability mass reaching each terminal state, in exact rational arithmetic
(`fractions.Fraction`), and accumulates the terminal values directly.

The two procedures are algorithmically different, so agreement between them is
evidence that neither is wrong.  This matters for a published artefact: proving
the engine reproduces its own frozen output only shows it is *self*-consistent.

Model (see ``config/fig1_config.json``):
    worker m covers blocks {m, ..., m+d-1} mod K
    T_m = rho + X_m,  X_m iid Exp(mu)  =>  completion order is uniform, and
    the wait from j to j+1 completions is Exp(mu*(M-j)), mean 1/(mu*(M-j))
    stopping threshold b:  stop at the first j with |C(S_j)| >= b
    delay:  rho paid once, then 1/(mu*(M-j)) for each transition actually taken
    error:  1/|C| - 1/K, using the REALIZED coverage (overshoot retained)
"""
from __future__ import annotations

from fractions import Fraction


def coverage_bits(M: int, K: int, d: int) -> list[int]:
    """Per-worker block bitmask for the consecutive cyclic assignment."""
    return [sum(1 << k for k in range(K) if (k - m) % K < d) for m in range(M)]


def coverage_table(M: int, K: int, d: int) -> tuple[list[int], list[int]]:
    """(cov[S], |S|) for all 2^M completed-worker sets S, indexed by bitmask."""
    masks = coverage_bits(M, K, d)
    N = 1 << M
    cov = [0] * N
    cnt = [0] * N
    for s in range(1, N):
        low = s & (-s)
        rest = s ^ low
        cov[s] = cov[rest] | masks[low.bit_length() - 1]
        cnt[s] = cnt[rest] + 1
    return [bin(c).count("1") for c in cov], cnt


def ct_reference(M: int, K: int, d: int, rho: Fraction, mu: Fraction, b: int):
    """Exact expected coefficient error and expected delay for threshold ``b``.

    Returns ``(E[e], E[tau], total_terminal_mass)`` as ``Fraction``.  The
    terminal mass is returned so callers can assert the probabilities sum to
    exactly one rather than merely to within a tolerance.

    The waiting increment 1/(mu*(M-j)) is charged **only on transitions that are
    actually taken**, i.e. when the policy does not stop at level j.  Stopping
    after j completions means the wait from j to j+1 is never paid.
    """
    cov, cnt = coverage_table(M, K, d)
    N = 1 << M
    q = [Fraction(0)] * N
    q[0] = Fraction(1)
    err = Fraction(0)
    delay = Fraction(0)
    mass = Fraction(0)

    for j in range(M + 1):
        rem = M - j
        inc = Fraction(0) if rem == 0 else Fraction(1) / (mu * rem)
        for s in range(N):
            if cnt[s] != j or q[s] == 0:
                continue
            if cov[s] >= b:                       # terminal: no further wait
                err += q[s] * (Fraction(1, cov[s]) - Fraction(1, K))
                mass += q[s]
            elif rem > 0:                         # transition actually taken
                delay += q[s] * inc
                share = q[s] / rem
                for m in range(M):
                    if not (s >> m) & 1:
                        q[s | (1 << m)] += share

    return err, rho + delay, mass


def find_disjoint_family(M: int, K: int, d: int, available, need: int):
    """Master-side decoding step of PR-GC Thm. 4: pick ``need`` available workers
    whose cyclic d-sets are pairwise disjoint.  Returns the list, or None."""
    masks = coverage_bits(M, K, d)
    order = sorted(available)
    chosen: list[int] = []

    def bt(pos: int) -> bool:
        if len(chosen) == need:
            return True
        if len(order) - pos < need - len(chosen):
            return False
        for i in range(pos, len(order)):
            w = order[i]
            if all(masks[w] & masks[c] == 0 for c in chosen):
                chosen.append(w)
                if bt(i + 1):
                    return True
                chosen.pop()
        return False

    return list(chosen) if bt(0) else None