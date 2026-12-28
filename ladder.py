"""Two-leg spin-1/2 ladder with a selective field on the mediating rungs.

Exact diagonalisation. Sites are numbered 1..2N; rung n = sites (2n-1, 2n);
legs couple (2n-1, 2n+1) and (2n, 2n+2), i.e. BOTH legs, as in the original
Mathematica code (1.nb) and the 2026 Python notebook (NB01).

Convention: |0> = spin down (sigma_z = -1), the ground state of the field term
+h sigma_z on the mediating rungs (same as NB01).

Diagnostics that separate local generation from genuine transfer:
  * reference-qubit test: rung 1 starts maximally entangled with a 2-qubit
    reference R that does not evolve; any entanglement between R and rung N
    can only come from quantum information carried from rung 1 to rung N.
    Measured by the logarithmic negativity E_N(R:N) (max 2) and the coherent
    information I_c(R>N) = S(N) - S(RN) (max 2, > 0 means quantum capacity).
  * purity of rung 1 for a given input.
"""
import numpy as np
from functools import reduce

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([-1.0, 1.0]).astype(complex)       # basis index 0 = |0> = spin down

BELL = {
    "Phi+": np.array([1, 0, 0, 1]) / np.sqrt(2),
    "Phi-": np.array([1, 0, 0, -1]) / np.sqrt(2),
    "Psi+": np.array([0, 1, 1, 0]) / np.sqrt(2),
    "Psi-": np.array([0, 1, -1, 0]) / np.sqrt(2),
    "00":   np.array([1, 0, 0, 0]),
}


def _op(n, ops):
    return reduce(np.kron, [ops.get(k, I2) for k in range(n)])


def _bond(n, a, b, J, g, d):
    return J * ((1 + g) / 2 * _op(n, {a: X, b: X}) + (1 - g) / 2 * _op(n, {a: Y, b: Y})
                + d * _op(n, {a: Z, b: Z}))


def hamiltonian(N, Jr=1.0, Jl=1.0, g=1.0, d=0.5, h=100.0, legs=True, field_rungs=None):
    """field_rungs: list of rung indices (1-based) carrying the field; default 2..N-1."""
    n = 2 * N
    H = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for r in range(N):
        H += _bond(n, 2 * r, 2 * r + 1, Jr, g, d)
    if legs:
        for r in range(N - 1):
            H += _bond(n, 2 * r, 2 * r + 2, Jl, g, d)          # top leg
            H += _bond(n, 2 * r + 1, 2 * r + 3, Jl, g, d)      # bottom leg
    rungs = range(2, N) if field_rungs is None else field_rungs
    for r in rungs:
        H += h * (_op(n, {2 * r - 2: Z}) + _op(n, {2 * r - 1: Z}))
    return H


def ptrace(psi, keep, n):
    p = psi.reshape([2] * n)
    other = [k for k in range(n) if k not in keep]
    m = np.transpose(p, list(keep) + other).reshape(2 ** len(keep), -1)
    return m @ m.conj().T


def concurrence(r):
    yy = np.kron(Y, Y)
    ev = np.sqrt(np.abs(np.sort(np.linalg.eigvals(r @ yy @ r.conj() @ yy).real)[::-1]))
    return max(0.0, ev[0] - ev[1] - ev[2] - ev[3])


def entropy(r):
    w = np.clip(np.linalg.eigvalsh(r), 1e-15, None)
    return float(-(w * np.log2(w)).sum())


def log_negativity(rho, dA, dB):
    r = rho.reshape(dA, dB, dA, dB).transpose(0, 3, 2, 1).reshape(dA * dB, dA * dB)
    return float(np.log2(np.abs(np.linalg.eigvalsh(r)).sum()))


class Ladder:
    def __init__(self, N, **kw):
        self.N, self.n = N, 2 * N
        self.E, self.V = np.linalg.eigh(hamiltonian(N, **kw))

    def _evolve(self, c0, t):
        return self.V @ (np.exp(-1j * self.E * t)[:, None] * c0)

    def input_state(self, name):
        rest = np.zeros(2 ** (self.n - 2)); rest[0] = 1
        return np.kron(BELL[name], rest)

    def pair_dynamics(self, name, ts):
        """Concurrences of every rung and purity of rung 1 / rung N for a given input."""
        c0 = (self.V.conj().T @ self.input_state(name))[:, None]
        out = {"C": [], "P1": [], "PN": []}
        for t in ts:
            p = self._evolve(c0, t)[:, 0]
            out["C"].append([concurrence(ptrace(p, [2 * r, 2 * r + 1], self.n)) for r in range(self.N)])
            r1, rN = ptrace(p, [0, 1], self.n), ptrace(p, [self.n - 2, self.n - 1], self.n)
            out["P1"].append(float(np.real(np.trace(r1 @ r1))))
            out["PN"].append(float(np.real(np.trace(rN @ rN))))
        return {k: np.array(v) for k, v in out.items()}

    def reference_test(self, ts):
        """Rung 1 maximally entangled with a 2-qubit reference R; returns E_N(R:N), I_c(R>N)."""
        rest = np.zeros(2 ** (self.n - 2)); rest[0] = 1
        cols = np.stack([np.kron(np.eye(4)[k], rest) for k in range(4)], 1) / 2.0  # (dim, 4)
        c0 = self.V.conj().T @ cols
        EN, IC = [], []
        for t in ts:
            ps = self._evolve(c0, t).T                       # (4 = R index, dim)
            full = ps.reshape(-1)                            # R (2 qubits) then system
            nt = self.n + 2
            rRN = ptrace(full, [0, 1, nt - 2, nt - 1], nt)
            rN = ptrace(full, [nt - 2, nt - 1], nt)
            EN.append(log_negativity(rRN, 4, 4))
            IC.append(entropy(rN) - entropy(rRN))
        return np.array(EN), np.array(IC)


def first_transfer_peak(L, Tmax, n_coarse=1500, n_fine=200):
    """E_N(R:N) is smooth (invariant under local unitaries on rung N), so a coarse grid
    finds the first big maximum; it is then refined. Returns (t_star, E_N max, I_c at t_star)."""
    ts = np.linspace(0, Tmax, n_coarse)
    EN, _ = L.reference_test(ts)
    k = int(EN.argmax())
    lo, hi = ts[max(k - 2, 0)], ts[min(k + 2, n_coarse - 1)]
    tf = np.linspace(lo, hi, n_fine)
    ENf, ICf = L.reference_test(tf)
    j = int(ENf.argmax())
    return float(tf[j]), float(ENf[j]), float(ICf[j]), bool(k >= n_coarse - 3)
