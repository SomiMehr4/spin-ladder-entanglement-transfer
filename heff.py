"""Exact low-energy effective Hamiltonian of the two terminal rungs (des Cloizeaux / Bloch).
P = projector on 'all mediating spins down' (field ground state). H_eff acts on 16 states of rung 1 + rung N."""
import numpy as np
from ladder import hamiltonian

def heff(N, **kw):
    n = 2 * N; H = hamiltonian(N, **kw); E, V = np.linalg.eigh(H)
    # basis index bits: site0 is most significant. P-subspace: sites 2..n-3 all index 0 (down)
    idx = []
    for a in range(4):
        for b in range(4):
            s1 = [(a >> 1) & 1, a & 1]; sN = [(b >> 1) & 1, b & 1]
            bits = s1 + [0] * (n - 4) + sN
            idx.append(int("".join(map(str, bits)), 2))
    idx = np.array(idx)
    w = np.sum(np.abs(V[idx, :]) ** 2, axis=0)          # weight of each eigenstate in P-subspace
    sel = np.argsort(w)[-16:]                            # the 16 eigenstates living mostly in P
    A = V[idx][:, sel]                                   # 16x16 projected eigenvectors
    S = A @ A.conj().T
    ev, U = np.linalg.eigh(S); Sm12 = U @ np.diag(ev ** -0.5) @ U.conj().T
    B = Sm12 @ A                                         # orthonormalised
    return B @ np.diag(E[sel]) @ B.conj().T, w[sel].min()

def split(Heff):
    """Write H_eff = H1 x I + I x HN + H_int (rung 1 x rung N, 4x4 each)."""
    T = Heff.reshape(4, 4, 4, 4)
    H1 = np.einsum('ajbj->ab', T) / 4; HN = np.einsum('iaib->ab', T) / 4
    c = np.trace(Heff).real / 16
    H1 -= c / 2 * np.eye(4) * 0; HN -= 0
    Hint = Heff - np.kron(H1, np.eye(4)) - np.kron(np.eye(4), HN) + c * np.eye(16)
    return H1, HN, Hint
