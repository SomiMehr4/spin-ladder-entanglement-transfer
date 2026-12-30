"""Convergence test for the best local correction: number of random starts, and an upper bound.
F_e = <Phi|(1 x W) rho (1 x W^+)|Phi> <= largest eigenvalue of rho_RN for any W."""
import numpy as np
from ladder_fast import FastLadder, choi_states, best_fidelity
cases = [(3, 20, None, 58.2), (4, 10, [2, 3], 1062.2), (5, 10, [2, 4], 645.8), (5, 20, [2, 4], 3091.8)]
for N, h, fr, t in cases:
    L = FastLadder(N, h=h, d=0.5, g=1.0, field_rungs=fr)
    rho = choi_states(L, [t])[0]
    res = {r: best_fidelity(rho, restarts=r, seed=11)[1] for r in (3, 20, 100)}
    lam = np.linalg.eigvalsh(rho).max()
    print(f"N={N} h={h} t={t}: F_e with 3/20/100 starts = {res[3]:.5f}/{res[20]:.5f}/{res[100]:.5f}; "
          f"F_avg={(4*res[100]+1)/5:.4f}; upper bound lambda_max={lam:.4f}", flush=True)
