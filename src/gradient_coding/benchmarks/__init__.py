"""Third-party constructions that this work is compared against.

``raviv_agc``
    Approximate gradient coding with the linear decoder (AGC-LD) and the
    normalisation-constrained optimal decoder (AGC-OD).
    Raviv, Tamo, Tandon, Dimakis, *Gradient Coding From Cyclic MDS Codes and
    Expander Graphs*, IEEE Trans. Inf. Theory 66(12):7475-7494, 2020.

``sarmasarkar_prgc``
    Partial-recovery gradient coding (PR-GC).
    Sarmasarkar, Lalitha, Karamchandani, *On Gradient Coding With Partial
    Recovery*, IEEE Trans. Commun. 71(2):644-659, 2023.

Both are re-implemented from the source papers and mapped onto the *same*
aggregate-coefficient feasible set as the proposed policies, so that the
coefficient error is directly comparable:

    a_k = 0 for blocks unavailable to the returned workers
    sum_k a_k = 1                                (unit coefficient mass)
    e(a)  = || a - (1/K) 1_K ||_2^2
"""