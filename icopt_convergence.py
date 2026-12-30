"""Convergence of the coherent information optimized over input states (restarts and seeds)."""
import numpy as np
from ladder_fast import FastLadder, choi_states, max_coherent_info
for N, fr, h, t in [(4, None, 50, 16070), (5, [2, 4], 20, 2012), (6, None, 5, 9452), (7, None, 5, 27638)]:
    L = FastLadder(N, h=h, d=0.5, g=1.0, field_rungs=fr); C = choi_states(L, [t])[0]
    r = [max_coherent_info(C, restarts=k, seed=s) for k, s in ((8, 0), (8, 1), (30, 2))]
    print(f"N={N} h={h} t={t}: I_c^opt with 8 starts (seed 0) = {r[0]:.4f}, 8 starts (seed 1) = {r[1]:.4f}, 30 starts = {r[2]:.4f}", flush=True)
