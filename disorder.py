"""Robustness of genuine transfer (N=3) to static disorder.
Each bond J -> J(1+delta*e), each field h -> h(1+delta*e), e uniform in [-1,1].
Separately: anisotropy disorder d -> d(1+delta*e) per bond."""
import numpy as np, sys
from ladder import _op, X, Y, Z, log_negativity, entropy

def H_dis(N, h, g, d, rng, dJ, dh, dd):
    n = 2 * N; H = np.zeros((2 ** n,) * 2, complex)
    bonds = [(2 * r, 2 * r + 1) for r in range(N)] + [(2 * r + k, 2 * r + 2 + k) for r in range(N - 1) for k in (0, 1)]
    for a, b in bonds:
        J = 1 + dJ * rng.uniform(-1, 1); dl = d * (1 + dd * rng.uniform(-1, 1))
        H += J * ((1 + g) / 2 * _op(n, {a: X, b: X}) + (1 - g) / 2 * _op(n, {a: Y, b: Y}) + dl * _op(n, {a: Z, b: Z}))
    for r in range(2, N):
        for s in (2 * r - 2, 2 * r - 1):
            H += h * (1 + dh * rng.uniform(-1, 1)) * _op(n, {s: Z})
    return H

def ref_test(H, N, ts):
    n = 2 * N; E, V = np.linalg.eigh(H)
    rest = np.zeros(2 ** (n - 2)); rest[0] = 1
    c0 = V.conj().T @ np.stack([np.kron(np.eye(4)[k], rest) for k in range(4)], 1) / 2
    EN, IC = [], []
    for t in ts:
        A = (V @ (np.exp(-1j * E * t)[:, None] * c0)).T.reshape(4, -1, 4)
        rho = np.einsum("kra,lrb->kalb", A, A.conj()).reshape(16, 16)
        rN = np.einsum("kakb->ab", rho.reshape(4, 4, 4, 4))
        EN.append(log_negativity(rho, 4, 4)); IC.append(entropy(rN) - entropy(rho))
    return np.array(EN), np.array(IC)

if __name__ == "__main__":
    N, g, d = 3, 1.0, 0.5
    REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    deltas = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
    for h in (20, 50):
        ts = np.linspace(0, 6 * h, 1500)          # window up to ~2 t*
        for kind in ("J,h", "J", "h", "d"):
            row = []
            for dl in deltas:
                rng = np.random.default_rng(7); vals = []
                for rep in range(REPS if dl else 1):
                    Hm = H_dis(N, h, g, d, rng, dl if kind in ("J,h", "J") else 0, dl if kind in ("J,h", "h") else 0, dl if kind == "d" else 0)
                    EN, IC = ref_test(Hm, N, ts); k = EN.argmax()
                    if dl == 0: kc = k
                    vals.append((EN[k], IC[k], EN[kc]))
                v = np.array(vals); se = v[:, 0].std() / np.sqrt(len(v)); row.append((dl, v[:, 0].mean(), v[:, 0].std(), v[:, 1].mean(), se, v[:, 2].mean(), v[:, 2].std()))
                print(f"h={h} disorder in {kind:3s} delta={dl:<6}: <max E_N>={v[:,0].mean():.3f} +- {v[:,0].std():.3f} (s.e. {v[:,0].std()/np.sqrt(len(v)):.3f}), <I_c>={v[:,1].mean():+.3f}, E_N at fixed clean t*={v[:,2].mean():.3f}", flush=True)
            np.save(f"disorder_h{h}_{kind.replace(',','')}.npy", np.array(row))
