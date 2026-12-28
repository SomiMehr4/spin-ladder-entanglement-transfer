"""Data for Figs. 2 and 4 (N=3)."""
import numpy as np
from ladder import Ladder, BELL
from pert_N3 import heff2
from ladder import log_negativity
out = {}
# Fig 2a: short-time concurrences with Phi+ on rung 1 (old measure), legs on/off, h=20
ts_s = np.linspace(0, 4, 400)
for legs in (True, False):
    L = Ladder(3, h=20, d=0.5, g=1.0, legs=legs)
    r = L.pair_dynamics("Phi+", ts_s); out[f"C_legs{int(legs)}"] = r["C"]
    r0 = L.pair_dynamics("00", ts_s); out[f"C00_legs{int(legs)}"] = r0["C"]
out["ts_s"] = ts_s
# Fig 2b: reference test vs t/h, legs on/off, h=20
ts_l = np.linspace(0, 6 * 20, 1200)
for legs in (True, False):
    L = Ladder(3, h=20, d=0.5, g=1.0, legs=legs)
    EN, IC = L.reference_test(ts_l); out[f"EN_legs{int(legs)}"] = EN; out[f"IC_legs{int(legs)}"] = IC
out["ts_l"] = ts_l
# Fig 4: collapse for several h + secular model
for h in (20, 50, 200):
    L = Ladder(3, h=h, d=0.5, g=1.0); tt = np.linspace(0, 6 * h, 1500)
    EN, IC = L.reference_test(tt); out[f"col_EN_h{h}"] = EN; out[f"col_t_h{h}"] = tt / h
PVP, K = heff2(1.0, g=1.0, d=0.5)
E0, U = np.linalg.eigh(PVP); Kd = U.conj().T @ K @ U
Ks = U @ np.where(np.abs(E0[:, None] - E0[None, :]) < 1e-9, Kd, 0) @ U.conj().T
ev, W = np.linalg.eigh(Ks); I4 = np.eye(4)
cols = np.stack([np.kron(I4[k], I4[0]) for k in range(4)], 1) / 2
tau = np.linspace(0, 6, 1500); ENs = []
for t in tau:
    A = (W @ np.diag(np.exp(-1j * ev * t)) @ W.conj().T @ cols).T.reshape(4, 4, 4)
    ENs.append(log_negativity(np.einsum('kra,lrb->kalb', A, A.conj()).reshape(16, 16), 4, 4))
out["sec_tau"] = tau; out["sec_EN"] = np.array(ENs)
np.savez("figdata_N3.npz", **out); print("ok")
