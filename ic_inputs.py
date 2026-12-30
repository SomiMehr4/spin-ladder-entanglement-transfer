"""Coherent information optimized over the input state, and time-grid refinement, for N=6 and 7.
Uses the long-window data (long_*.npy) to locate the maxima."""
import numpy as np, glob
from ladder_fast import FastLadder, reference_test_rest, choi_states, max_coherent_info, best_fidelity
import sys
import os
def _p(f):
    """Use the file in this folder if present, otherwise the stored copy in data/."""
    return f if os.path.exists(f) else os.path.join("data", f)

cases = [(6, "full", 5), (7, "full", 5), (7, "barrier", 10), (7, "barrier", 20)] if len(sys.argv) < 2 else [(5, "full", 10), (6, "barrier", 10), (6, "barrier", 20), (4, "full", 50), (5, "barrier", 20)]
for N, geo, h in cases:
    ts, EN, IC = np.load(_p(f"long_N{N}_{geo}_h{h}.npy"))
    L = FastLadder(N, h=h, d=0.5, g=1.0, field_rungs=[2, N - 1] if geo == "barrier" else None)
    rest = np.zeros(2 ** (2 * N - 2)); rest[0] = 1
    dt = ts[1] - ts[0]
    out = []
    for k in (int(EN.argmax()), int(IC.argmax())):
        tf = np.linspace(ts[k] - 2 * dt, ts[k] + 2 * dt, 201)       # 50x finer grid near the maximum
        ENf, ICf = reference_test_rest(L, rest, tf)
        out.append((tf[ENf.argmax()], ENf.max(), tf[ICf.argmax()], ICf.max()))
    t_best = out[1][2]
    C = choi_states(L, [t_best])[0]
    icopt = max_coherent_info(C, restarts=12)
    tE = out[0][0]; CE = choi_states(L, [tE])[0]; F0, Fe, Fav = best_fidelity(CE, restarts=20)
    print(f"N={N} {geo} h={h}: refined max E_N={max(o[1] for o in out):.3f}, refined max I_c(mixed input)={max(o[3] for o in out):+.3f} "
          f"at t={t_best:.0f}; I_c optimized over inputs at that time={icopt:+.3f}; best F_avg at t={tE:.0f}: {Fav:.3f}", flush=True)
