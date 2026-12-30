"""Longer windows for the remaining N=4,5,6 entries of Tables I and II."""
import numpy as np, time
from ladder_fast import FastLadder
cases = [(4, "full", 50, 150000, 6000), (5, "full", 10, 150000, 8000), (5, "barrier", 10, 100000, 6000),
         (5, "barrier", 20, 100000, 6000), (6, "barrier", 10, 150000, 8000), (6, "barrier", 20, 150000, 8000),
         (4, "barrier", 10, 100000, 6000)]
for N, geo, h, T, npts in cases:
    t0 = time.time()
    L = FastLadder(N, h=h, d=0.5, g=1.0, field_rungs=[2, N - 1] if geo == "barrier" else None)
    ts = np.linspace(0, T, npts); EN, IC = L.reference_test(ts)
    k, j = EN.argmax(), IC.argmax()
    print(f"N={N} {geo} h={h} T={T}: max E_N={EN[k]:.3f} @t={ts[k]:.0f} (I_c {IC[k]:+.3f}); max I_c={IC[j]:+.3f} @t={ts[j]:.0f} (E_N {EN[j]:.3f}) [{time.time()-t0:.0f}s]", flush=True)
    np.save(f"long_N{N}_{geo}_h{h}.npy", np.vstack([ts, EN, IC]))
