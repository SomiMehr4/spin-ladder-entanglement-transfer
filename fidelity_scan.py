import numpy as np, time
from ladder_fast import FastLadder, reference_test_rest, choi_states, best_fidelity
cases = [(3, 20, None, 120), (3, 50, None, 300), (4, 10, [2, 3], 3000), (4, 50, None, 30000),
         (5, 10, [2, 4], 3000), (5, 20, [2, 4], 6000), (5, 10, None, 20000),
         (6, 5, None, 20000), (6, 20, [2, 5], 20000), (7, 5, None, 20000)]
for N, h, fr, T in cases:
    t0 = time.time()
    L = FastLadder(N, h=h, d=0.5, g=1.0, field_rungs=fr)
    rest = np.zeros(2 ** (2 * N - 2)); rest[0] = 1
    ts = np.linspace(0, T, 3000)
    EN, IC = reference_test_rest(L, rest, ts)
    top = np.argsort(EN)[-8:]
    best = (0, 0, 0, 0)
    for k in top:
        tf = np.linspace(ts[max(k - 1, 0)], ts[min(k + 1, 2999)], 21)
        for t, rho in zip(tf, choi_states(L, tf)):
            F0, Fe, Fav = best_fidelity(rho, restarts=3)
            if Fav > best[2]: best = (t, F0, Fav, Fe)
    geo = "full" if fr is None else "barrier"
    print(f"N={N} {geo:7s} h={h:3}: max F_avg(corrected)={best[2]:.4f} at t={best[0]:.1f} "
          f"(F_e={best[3]:.4f}; uncorrected F_e={best[1]:.4f}); max E_N={EN.max():.3f} [{time.time()-t0:.0f}s]", flush=True)
