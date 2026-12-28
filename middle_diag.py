"""Step 1: what happens inside the free middle rungs (barrier geometry)?"""
import numpy as np
from ladder_fast import FastLadder, evolve
from ladder import ptrace, concurrence, entropy
np.random.seed(1)
for N, h in [(5, 10), (5, 20), (6, 10), (6, 20)]:
    L = FastLadder(N, h=h, d=0.5, g=1.0, field_rungs=[2, N - 1])
    n = 2 * N
    v0 = np.zeros(2 ** n); v0[0] = 1.0            # all spins down
    ts = np.sort(np.random.uniform(0, 3000, 300))
    ps = evolve(L, v0, ts)
    up = np.zeros(N); C = np.zeros(N); MI34 = []; MI_end_mid = []
    for p in ps:
        for r in range(N):
            rr = ptrace(p, [2 * r, 2 * r + 1], n)
            up[r] += np.real(rr[1, 1] + rr[2, 2] + 2 * rr[3, 3])
            C[r] += concurrence(rr)
        if N == 6:
            a, b = [4, 5], [6, 7]
            MI34.append(entropy(ptrace(p, a, n)) + entropy(ptrace(p, b, n)) - entropy(ptrace(p, a + b, n)))
        # MI between free middle (rungs 3..N-2) and rung 1 + rung N together
        mid = list(range(4, 2 * N - 4)); ends = [0, 1, n - 2, n - 1]
        MI_end_mid.append(entropy(ptrace(p, mid, n)) + entropy(ptrace(p, ends, n)) - entropy(ptrace(p, mid + ends, n)))
    k = len(ts)
    print(f"N={N} h={h}: mean up-spins per rung {np.round(up/k,3)}")
    print(f"           mean concurrence per rung {np.round(C/k,3)}")
    if N == 6: print(f"           mean MI(rung3:rung4) = {np.mean(MI34):.3f}  (max {np.max(MI34):.3f})")
    print(f"           mean MI(free middle : end rungs) = {np.mean(MI_end_mid):.4f} (max {np.max(MI_end_mid):.4f})", flush=True)
