"""Second-order (Schrieffer-Wolff) effective Hamiltonian for N=3 and the
transfer time from its resonant (secular) part. Compared with exact ED."""
import numpy as np
from ladder import hamiltonian, _op, Z, log_negativity, entropy
from heff import heff

def pieces(N=3, **kw):
    n = 2 * N
    H0 = hamiltonian(N, **{**kw, 'h': 0.0})          # all J terms
    F = hamiltonian(N, **{**kw, 'h': 1.0}) - H0      # field operator (coefficient of h)
    fd = np.real(np.diag(F)); fmin = fd.min()
    P = np.where(np.isclose(fd, fmin))[0]            # mediating spins all down
    Q1 = np.where(np.isclose(fd, fmin + 2))[0]       # one mediating spin up
    return H0, fd, P, Q1

def heff2(h, N=3, **kw):
    H0, fd, P, Q1 = pieces(N, **kw)
    PVP = H0[np.ix_(P, P)]
    K = -0.5 * H0[np.ix_(P, Q1)] @ H0[np.ix_(Q1, P)]   # / h
    return PVP, K

g, d = 1.0, 0.5
PVP, K = heff2(1.0, g=g, d=d)
# compare with exact H_eff at large h (same 16-state ordering: rung1 bits then rungN bits)
for h in (50, 200):
    He, wmin = heff(3, h=h, g=g, d=d)
    Ha = PVP + K / h
    off = lambda M: M - np.trace(M) / 16 * np.eye(16)
    print(f"h={h}: |H_exact - H_2nd| = {np.abs(off(He) - off(Ha)).max():.2e}  (|K/h| = {np.abs(K).max()/h:.2e})")

# secular part in the eigenbasis of the local (zeroth-order) Hamiltonian PVP
E0, U = np.linalg.eigh(PVP)
Kd = U.conj().T @ K @ U
res = np.abs(E0[:, None] - E0[None, :]) < 1e-9
Ks = U @ np.where(res, Kd, 0) @ U.conj().T             # resonant part only
print("zeroth-order levels:", np.round(np.unique(np.round(E0, 6)), 4))

# reference test with Ks: rung1 entangled with R, rung N starts down. tau = t/h
I4 = np.eye(4); ts = np.linspace(0, 6, 3001)
ev, W = np.linalg.eigh(Ks)
cols = np.stack([np.kron(I4[k], I4[0]) for k in range(4)], 1) / 2
EN = []
for tau in ts:
    # interaction picture: local phases drop out of E_N(R:N) (local unitaries); evolve with Ks only
    M = (W @ np.diag(np.exp(-1j * ev * tau)) @ W.conj().T @ cols).T    # (k, 16)
    A = M.reshape(4, 4, 4)                                             # (k, rung1, rungN)
    rho = np.einsum('kra,lrb->kalb', A, A.conj()).reshape(16, 16)
    EN.append(log_negativity(rho, 4, 4))
EN = np.array(EN); i = int(np.argmax(EN[: len(ts)]))
# first peak
from scipy.signal import find_peaks
pk, _ = find_peaks(EN, height=1.0)
print("secular model: first peak tau* = t*/h =", round(ts[pk[0]], 3), " E_N =", round(EN[pk[0]], 3), "; global max", round(EN.max(), 3))
np.save("pert_N3_K.npy", K); np.save("pert_N3_PVP.npy", PVP)
