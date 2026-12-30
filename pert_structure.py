import numpy as np
from pert_N3 import heff2
np.set_printoptions(precision=4, suppress=True, linewidth=150)
PVP, K = heff2(1.0, g=1.0, d=0.5)
# local eigenbasis of a single end rung (4x4): PVP = h1 x I + I x hN
T = PVP.reshape(4,4,4,4); h1 = np.einsum('ajbj->ab', T)/4; hN = np.einsum('iaib->ab', T)/4
e1, u1 = np.linalg.eigh(h1); eN, uN = np.linalg.eigh(hN)
print("rung-1 levels", e1 - e1.mean(), "\nrung-N levels", eN - eN.mean())
U = np.kron(u1, uN); Kd = U.T @ K @ U
E = (e1[:,None] + eN[None,:]).ravel()
names = [f"{a}{b}" for a in "abcd" for b in "abcd"]
print("label: rung1 level x rungN level, levels sorted a<b<c<d")
for i in range(16):
    for j in range(i+1, 16):
        if abs(E[i]-E[j]) < 1e-9 and abs(Kd[i,j]) > 1e-9:
            print(f"resonant coupling {names[i]}<->{names[j]}: {Kd[i,j]:+.4f}  (energy {E[i]:.4f})")
print("diag shifts:", {names[i]: round(float(Kd[i, i].real), 4) for i in range(16)})
