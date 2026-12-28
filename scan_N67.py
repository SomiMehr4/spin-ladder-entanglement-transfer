import numpy as np, time, sys
from ladder_fast import FastLadder
N = int(sys.argv[1]); npts = int(sys.argv[2])
cases = [(geo, h, T) for geo, h, T in [
    ("barrier", 5, 20000), ("barrier", 10, 20000), ("barrier", 20, 20000),
    ("full", 3, 20000), ("full", 5, 20000), ("full", 10, 20000)]]
for geo, h, T in cases:
    t0 = time.time()
    fr = [2, N - 1] if geo == "barrier" else None
    L = FastLadder(N, h=h, d=0.5, g=1.0, field_rungs=fr)
    ts = np.linspace(0, T, npts)
    EN, IC = L.reference_test(ts)
    k = EN.argmax(); j = IC.argmax()
    # first time E_N exceeds 1.5 (if ever)
    over = np.where(EN > 1.5)[0]; tf = ts[over[0]] if len(over) else -1
    print(f"N={N} {geo:7s} h={h:3}: max E_N={EN[k]:.3f} at t={ts[k]:.0f}, I_c there={IC[k]:.3f}, "
          f"max I_c={IC[j]:.3f} at t={ts[j]:.0f}, first E_N>1.5 at t={tf:.0f} [{time.time()-t0:.0f}s]", flush=True)
    np.save(f"scan_N{N}_{geo}_h{h}.npy", np.vstack([ts, EN, IC]))
