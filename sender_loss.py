"""The sender loses what the receiver gains (N=3).
E_N(R:1) and E_N(R:N) in the reference test, and purity of rung 1 for product input |00>."""
import numpy as np
from ladder import Ladder, ptrace, log_negativity
import os
def _p(f):
    """Use the file in this folder if present, otherwise the stored copy in data/."""
    return f if os.path.exists(f) else os.path.join("data", f)

N, h = 3, 20
L = Ladder(N, h=h, d=0.5, g=1.0); n = 2 * N
ts = np.linspace(0, 6 * h, 1200)
rest = np.zeros(2 ** (n - 2)); rest[0] = 1
c0 = L.V.conj().T @ (np.stack([np.kron(np.eye(4)[k], rest) for k in range(4)], 1) / 2)
EN1, ENN, P1 = [], [], []
for t in ts:
    full = L._evolve(c0, t).T.reshape(-1); nt = n + 2
    EN1.append(log_negativity(ptrace(full, [0, 1, 2, 3], nt), 4, 4))
    ENN.append(log_negativity(ptrace(full, [0, 1, nt - 2, nt - 1], nt), 4, 4))
r = L.pair_dynamics("00", ts); P1 = r["P1"]
EN1, ENN = np.array(EN1), np.array(ENN)
k = ENN.argmax()
print(f"at t*={ts[k]:.1f}: E_N(R:N)={ENN[k]:.3f}, E_N(R:1)={EN1[k]:.3f}; E_N(R:1)+E_N(R:N) range {np.min(EN1+ENN):.2f}-{np.max(EN1+ENN):.2f}")
print(f"product input |00>: rung-1 purity min={P1.min():.3f}, mean={P1.mean():.3f}")
d = np.load(_p("figdata_N3.npz")); d = dict(d); d["EN1_legs1"] = EN1; d["P1_00"] = P1; np.savez("figdata_N3.npz", **d)
