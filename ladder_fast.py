"""Fast exact diagonalisation of the two-leg ladder for N up to 7 (14 spins).

Same model and conventions as ladder.py (|0> = spin down, qubit 0 = most
significant bit, rung n = qubits 2n-2, 2n-1, both legs coupled), but
  * H is real (sigma_y sigma_y is real), built directly from bit operations,
  * H conserves the parity of the number of up spins, so it splits into two
    blocks of size 2^(2N-1), each diagonalised separately.
For N = 7 each block is 8192 x 8192 real, which fits in memory.

Bond J[(1+g)/2 XX + (1-g)/2 YY + d ZZ] acting on bits (a, b):
  flips both bits with amplitude J*g if the bits are equal (pair creation /
  annihilation) and J if they differ (hopping); diagonal J*d*z_a*z_b.
"""
import numpy as np
from ladder import log_negativity, entropy


def bonds(N, Jr, Jl, legs):
    out = [(2 * r, 2 * r + 1, Jr) for r in range(N)]
    if legs:
        for r in range(N - 1):
            out += [(2 * r, 2 * r + 2, Jl), (2 * r + 1, 2 * r + 3, Jl)]
    return out


def sector_hamiltonian(N, parity, Jr=1.0, Jl=1.0, g=1.0, d=0.5, h=100.0,
                       legs=True, field_rungs=None):
    n = 2 * N
    states = np.arange(2 ** n)
    pc = np.array([bin(s).count("1") for s in states])
    idx = states[pc % 2 == parity]
    pos = -np.ones(2 ** n, dtype=np.int64); pos[idx] = np.arange(len(idx))
    bit = lambda q: n - 1 - q
    z = lambda q: 2.0 * ((idx >> bit(q)) & 1) - 1.0
    H = np.zeros((len(idx), len(idx)))
    diag = np.zeros(len(idx))
    for a, b, J in bonds(N, Jr, Jl, legs):
        diag += J * d * z(a) * z(b)
        ba, bb = (idx >> bit(a)) & 1, (idx >> bit(b)) & 1
        amp = np.where(ba == bb, J * g, J)
        tgt = pos[idx ^ ((1 << bit(a)) | (1 << bit(b)))]
        H[tgt, np.arange(len(idx))] += amp
    rungs = range(2, N) if field_rungs is None else field_rungs
    for r in rungs:
        diag += h * (z(2 * r - 2) + z(2 * r - 1))
    H[np.arange(len(idx)), np.arange(len(idx))] += diag
    return idx, H


class FastLadder:
    def __init__(self, N, **kw):
        self.N, self.n = N, 2 * N
        self.sec = {}
        for p in (0, 1):
            idx, H = sector_hamiltonian(N, p, **kw)
            E, V = np.linalg.eigh(H)
            del H
            self.sec[p] = (idx, E, V)
        # reference test inputs: rung 1 in basis state k, rest down
        self.k_state = [k << (self.n - 2) for k in range(4)]

    def reference_test(self, ts, chunk=50):
        rest = np.zeros(2 ** (self.n - 2)); rest[0] = 1
        return reference_test_rest(self, rest, ts, chunk)


# ---------- general initial states and local observables (added 28 Dec) ----------
def _sector_coeffs(L, vec):
    """Expansion of a full-space real/complex vector of definite parity in its block."""
    nz = np.nonzero(np.abs(vec) > 1e-14)[0]
    p = bin(int(nz[0])).count("1") % 2
    idx, E, V = L.sec[p]
    return p, V.T @ vec[idx]


def evolve(L, vec, ts):
    p, c = _sector_coeffs(L, vec)
    idx, E, V = L.sec[p]
    out = np.zeros((len(ts), 2 ** L.n), dtype=complex)
    for i, t in enumerate(ts):
        out[i, idx] = V @ (np.exp(-1j * E * t) * c)
    return out


def _rmul(V, P):
    """V (real) times complex matrix P without converting V to complex."""
    return V @ P.real + 1j * (V @ P.imag)


def reference_test_rest(L, rest, ts, chunk=50):
    """Reference test with an arbitrary (definite-parity) state of rungs 2..N.
    Time points are processed in blocks (matrix-matrix products)."""
    dim = 2 ** L.n
    cols = [np.kron(np.eye(4)[k], rest) for k in range(4)]
    co = [_sector_coeffs(L, v) for v in cols]
    ts = np.asarray(ts, float)
    EN, IC = [], []
    for s0 in range(0, len(ts), chunk):
        tb = ts[s0:s0 + chunk]
        M = np.zeros((len(tb), 4, dim), dtype=complex)
        for k, (p, c) in enumerate(co):
            idx, E, V = L.sec[p]
            P = np.exp(-1j * np.outer(E, tb)) * c[:, None]       # (blockdim, nt)
            M[:, k, idx] = _rmul(V, P).T
        for m in M:
            A = m.reshape(4, dim // 4, 4)
            rho = np.einsum("kra,lrb->kalb", A, A.conj()).reshape(16, 16) / 4.0
            rN = np.einsum("kakb->ab", rho.reshape(4, 4, 4, 4))
            EN.append(log_negativity(rho, 4, 4)); IC.append(entropy(rN) - entropy(rho))
    return np.array(EN), np.array(IC)


def middle_ground_state(N, Jr=1.0, Jl=1.0, g=1.0, d=0.5, free=None):
    """Ground state of the free middle rungs (default 3..N-2), with the frozen
    down spins of rungs 2 and N-1 acting as a field -d*Jl*z on its edge spins.
    Returned as a vector on the qubits of those rungs, plus its energy and gap."""
    free = list(range(3, N - 1)) if free is None else free
    m = len(free)
    Hm = np.zeros((2 ** (2 * m),) * 2)
    for p in (0, 1):
        pass
    # build with the same bit rules on a small ladder of m rungs
    import itertools
    nq = 2 * m
    states = np.arange(2 ** nq)
    bit = lambda q: nq - 1 - q
    z = lambda q: 2.0 * ((states >> bit(q)) & 1) - 1.0
    diag = np.zeros(2 ** nq)
    for a, b, J in bonds(m, Jr, Jl, True):
        diag += J * d * z(a) * z(b)
        ba, bb = (states >> bit(a)) & 1, (states >> bit(b)) & 1
        amp = np.where(ba == bb, J * g, J)
        Hm[states ^ ((1 << bit(a)) | (1 << bit(b))), states] += amp
    # frozen neighbours (z = -1) on the left of rung free[0] and right of free[-1]
    diag += -d * Jl * (z(0) + z(1) + z(nq - 2) + z(nq - 1))
    Hm[states, states] += diag
    E, V = np.linalg.eigh(Hm)
    return V[:, 0], E[0], E[1] - E[0]


def choi_states(L, ts, rest=None, chunk=50):
    """rho_{RN}(t): state of reference R (2 qubits) and rung N when rung 1 starts
    maximally entangled with R (Choi state of the rung1 -> rungN channel)."""
    if rest is None:
        rest = np.zeros(2 ** (L.n - 2)); rest[0] = 1
    dim = 2 ** L.n
    co = [_sector_coeffs(L, np.kron(np.eye(4)[k], rest)) for k in range(4)]
    out = []
    ts = np.asarray(ts, float)
    for s0 in range(0, len(ts), chunk):
        tb = ts[s0:s0 + chunk]
        M = np.zeros((len(tb), 4, dim), dtype=complex)
        for k, (p, c) in enumerate(co):
            idx, E, V = L.sec[p]
            M[:, k, idx] = _rmul(V, np.exp(-1j * np.outer(E, tb)) * c[:, None]).T
        for m in M:
            A = m.reshape(4, dim // 4, 4)
            out.append(np.einsum("kra,lrb->kalb", A, A.conj()).reshape(16, 16) / 4.0)
    return out


PHI = np.eye(4).reshape(16) / 2.0          # |Phi> = sum_k |k>_R |k>_N / 2


def best_fidelity(rho, restarts=6, seed=0):
    """Max over a local unitary W on rung N of the entanglement fidelity
    <Phi|(1 x W) rho (1 x W^dag)|Phi>; returns (F_e no correction, F_e best,
    average fidelity best = (4 F_e + 1)/5)."""
    from scipy.optimize import minimize
    from scipy.linalg import expm
    rng = np.random.default_rng(seed)
    def W_of(x):
        Hm = np.zeros((4, 4), complex)
        iu = np.triu_indices(4, 1)
        Hm[iu] = x[:6] + 1j * x[6:12]; Hm = Hm + Hm.conj().T
        Hm[np.diag_indices(4)] = x[12:16]
        return expm(1j * Hm)
    def Fe(x):
        v = np.kron(np.eye(4), W_of(x).conj().T) @ PHI
        return float(np.real(v.conj() @ rho @ v))
    F0 = float(np.real(PHI @ rho @ PHI))
    best = F0
    for r in range(restarts):
        x0 = rng.normal(scale=1.0 if r else 0.0, size=16)
        res = minimize(lambda x: -Fe(x), x0, method="BFGS")
        best = max(best, -res.fun)
    return F0, best, (4 * best + 1) / 5


def coherent_info_input(C, rho_in):
    """Coherent information of the rung1 -> rungN channel for input rho_in (4x4),
    from the Choi state C = rho_RN (R maximally mixed)."""
    from scipy.linalg import sqrtm
    M = sqrtm(rho_in.T)
    K = np.kron(M, np.eye(4))
    rho = 4 * K @ C @ K.conj().T
    rN = np.einsum("kakb->ab", rho.reshape(4, 4, 4, 4))
    return entropy(rN) - entropy(rho)


def max_coherent_info(C, restarts=20, seed=0):
    """Maximize the coherent information over input states (one use of the channel)."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    def rho_of(x):
        B = (x[:16] + 1j * x[16:]).reshape(4, 4)
        r = B @ B.conj().T
        return r / np.trace(r).real
    f = lambda x: -coherent_info_input(C, rho_of(x))
    best = coherent_info_input(C, np.eye(4) / 4)
    for r in range(restarts):
        x0 = rng.normal(size=32)
        res = minimize(f, x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
        res = minimize(f, res.x, method="BFGS")
        best = max(best, -res.fun)
    return best
