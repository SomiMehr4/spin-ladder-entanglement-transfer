"""Step 2: start the free middle in its own ground state ('quiet channel')."""
import numpy as np, time
from ladder_fast import FastLadder, reference_test_rest, middle_ground_state
dn = np.array([1.0, 0, 0, 0])                     # rung |00> = both down
for N, h, T, npts in [(5, 10, 6000, 3000), (5, 20, 6000, 3000), (6, 10, 20000, 3000), (6, 20, 20000, 3000)]:
    t0 = time.time()
    L = FastLadder(N, h=h, d=0.5, g=1.0, field_rungs=[2, N - 1])
    mid, E0, gap = middle_ground_state(N)
    rest_gs = np.kron(np.kron(dn, mid), np.kron(dn, dn))      # rung2, middle, rung N-1, rung N
    rest_dn = np.zeros(2 ** (2 * N - 2)); rest_dn[0] = 1
    ts = np.linspace(0, T, npts)
    for name, rest in [("all-down", rest_dn), ("middle-GS", rest_gs)]:
        EN, IC = reference_test_rest(L, rest, ts)
        k = EN.argmax()
        print(f"N={N} h={h} {name:9s}: max E_N={EN[k]:.3f} at t={ts[k]:.0f}, I_c there={IC[k]:.3f}, max I_c={IC.max():.3f}", flush=True)
        np.save(f"fix_N{N}_h{h}_{name}.npy", np.vstack([ts, EN, IC]))
    print(f"   [{time.time()-t0:.0f}s]", flush=True)
