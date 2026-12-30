"""Table data at the maximum of the FIRST lobe of E_N(R:N) above 1.5 (window-independent definition),
with a fine time grid around it, the coherent information (mixed input and optimized input),
and the best average fidelity after a local correction. Also the maximum over the full window."""
import sys
import numpy as np
from ladder_fast import FastLadder, reference_test_rest, choi_states, best_fidelity, max_coherent_info
import os
def _p(f):
    """Use the file in this folder if present, otherwise the stored copy in data/."""
    return f if os.path.exists(f) else os.path.join("data", f)

cases = [(3, "full", 20, 200, 2000), (3, "full", 50, 500, 2000), (4, "barrier", 10, None, None), (4, "full", 50, None, None),
         (5, "barrier", 10, None, None), (5, "barrier", 20, None, None), (5, "full", 10, None, None),
         (6, "full", 5, None, None), (6, "barrier", 10, None, None), (6, "barrier", 20, None, None),
         (7, "full", 5, None, None), (7, "barrier", 10, None, None), (7, "barrier", 20, None, None)]
if len(sys.argv) > 1:
    cases = [c for c in cases if c[0] == int(sys.argv[1])]
for N, geo, h, T, npts in cases:
    L = FastLadder(N, h=h, d=0.5, g=1.0, field_rungs=[2, N - 1] if (geo == "barrier" and N > 3) else None)
    rest = np.zeros(2 ** (2 * N - 2)); rest[0] = 1
    if T is None:
        ts, EN, IC = np.load(_p(f"long_N{N}_{geo}_h{h}.npy"))
    else:
        ts = np.linspace(0, T, npts); EN, IC = reference_test_rest(L, rest, ts)
    Twin = ts[-1]; gmax = EN.max()
    idx = np.where(EN > 1.5)[0]
    if len(idx) == 0:
        # No lobe above 1.5 (the two N=7 barrier rows): maximize E_N and I_c independently over t <= T,
        # each refined on a finer grid; I_c^opt and F_avg are evaluated at the time of the maximum of I_c.
        dt = ts[1] - ts[0]; res = {}
        for name, k in (("E", int(EN.argmax())), ("I", int(IC.argmax()))):
            tf = np.linspace(ts[k] - 2 * dt, ts[k] + 2 * dt, 161); ENf, ICf = reference_test_rest(L, rest, tf)
            res[name] = (ENf.max(), ICf.max(), tf[ICf.argmax()])
        Emax = max(res["E"][0], res["I"][0]); Imax, tI = max((res["E"][1], res["E"][2]), (res["I"][1], res["I"][2]))
        C = choi_states(L, [tI])[0]
        F0, Fe, Fav = best_fidelity(C, restarts=10); icopt = max_coherent_info(C, restarts=12)
        print(f"N={N} {geo:7s} h={h:3}: no E_N>1.5 for t<={Twin:.0f}; max E_N={Emax:.3f}, max I_c={Imax:+.3f} at t={tI:.0f}; "
              f"there I_c(opt input)={icopt:+.3f}, F_avg={Fav:.3f}", flush=True); continue
    i0 = idx[0]; i1 = i0
    while i1 + 1 < len(EN) and EN[i1 + 1] > 1.5: i1 += 1      # first lobe above the threshold
    i = i0 + int(EN[i0:i1 + 1].argmax())
    dt = ts[1] - ts[0]
    tf = np.linspace(ts[i] - 2 * dt, ts[i] + 2 * dt, 161); ENf, ICf = reference_test_rest(L, rest, tf)
    j = int(ENf.argmax()); t1 = tf[j]
    C = choi_states(L, [t1])[0]
    F0, Fe, Fav = best_fidelity(C, restarts=10)
    icopt = max_coherent_info(C, restarts=8)
    print(f"N={N} {geo:7s} h={h:3}: t1={t1:.0f}  E_N={ENf[j]:.3f}  I_c={ICf[j]:+.3f}  I_c(opt input)={icopt:+.3f}  F_avg={Fav:.3f}  | max E_N over t<={Twin:.0f}: {gmax:.3f}", flush=True)
