"""Fill the N=7 barrier h=20 row: refine the maximum of I_c near t=33917, then I_c^opt and best fidelity there."""
import numpy as np
from ladder_fast import FastLadder, reference_test_rest, choi_states, best_fidelity, max_coherent_info
import os
def _p(f):
    """Use the file in this folder if present, otherwise the stored copy in data/."""
    return f if os.path.exists(f) else os.path.join("data", f)

ts, EN, IC = np.load(_p("long_N7_barrier_h20.npy")); dt = ts[1] - ts[0]
L = FastLadder(7, h=20, d=0.5, g=1.0, field_rungs=[2, 6]); rest = np.zeros(2 ** 12); rest[0] = 1
for name, k in (("E_N", int(EN.argmax())), ("I_c", int(IC.argmax()))):
    tf = np.linspace(ts[k] - 2 * dt, ts[k] + 2 * dt, 161); ENf, ICf = reference_test_rest(L, rest, tf)
    print(f"refined around max {name}: max E_N={ENf.max():.3f} @ {tf[ENf.argmax()]:.1f}, max I_c={ICf.max():+.3f} @ {tf[ICf.argmax()]:.1f}", flush=True)
    if name == "I_c":
        t = tf[ICf.argmax()]; C = choi_states(L, [t])[0]
        print(f"at t={t:.1f}: I_c^opt={max_coherent_info(C, restarts=12):+.3f}, best F_avg={best_fidelity(C, restarts=10)[2]:.3f}", flush=True)
