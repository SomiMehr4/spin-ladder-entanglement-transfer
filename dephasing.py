"""Effect of local pure dephasing on genuine transfer (N=3, g=1, Delta=1/2).
Lindblad: d rho/dt = -i[H,rho] + gamma * sum_i (sz_i rho sz_i - rho)  (T2 = 1/(2 gamma)).
Choi state from the 16 operators |k><l| (x) |0..0><0..0|. Evolution in the eigenbasis of H
with the exact Liouvillian would be large; instead integrate in the H eigenbasis with RK45."""
import numpy as np, sys
from scipy.integrate import solve_ivp
from ladder import hamiltonian, log_negativity, entropy
N, h = 3, float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
n = 2 * N; dim = 2 ** n
H = np.real(hamiltonian(N, h=h, d=0.5, g=1.0))
E, V = np.linalg.eigh(H)
z = np.array([[1 - 2 * (1 - ((s >> (n - 1 - q)) & 1)) for q in range(n)] for s in range(dim)])  # z=-1 for bit 0
Dmat = (z @ z.T - n).astype(float)        # sum_i (z_i(a) z_i(b) - 1)
rest = np.zeros(2 ** (n - 2)); rest[0] = 1
def run(gamma, tmax, npts=600):
    X0 = []
    for k in range(4):
        for l in range(4):
            a = np.kron(np.eye(4)[k], rest); b = np.kron(np.eye(4)[l], rest)
            X0.append(np.outer(a, b))
    X0 = np.array(X0, complex)
    from scipy.linalg import expm
    I = np.eye(dim)
    # vec row-major: vec(A X B) = (A kron B^T) vec(X)
    Lsup = -1j * (np.kron(H, I) - np.kron(I, H.T)) + gamma * np.diag(Dmat.ravel())
    ts = np.linspace(0, tmax, npts); dt = ts[1] - ts[0]
    P = expm(Lsup * dt)
    Y = X0.reshape(16, -1).T.copy(); ys = [Y]
    for j in range(1, npts):
        Y = P @ Y; ys.append(Y)
    class S: pass
    sol = S(); sol.y = np.stack([y.T.ravel() for y in ys], 1)
    EN, IC = [], []
    for j in range(len(ts)):
        X = sol.y[:, j].reshape(4, 4, dim, dim)
        # rho_RN = 1/4 sum_kl |k><l| (x) Tr_rest X_kl ; rung N = last 2 qubits (fastest index)
        Xr = X.reshape(4, 4, dim // 4, 4, dim // 4, 4)
        red = np.einsum("klrarb->kalb", Xr)            # trace over rest
        rho = red.reshape(16, 16) / 4
        rN = np.einsum("kakb->ab", red.reshape(4, 4, 4, 4)) / 4
        EN.append(log_negativity(rho, 4, 4)); IC.append(entropy(rN) - entropy(rho))
    return ts, np.array(EN), np.array(IC)
tstar = 2.9 * h
for gt in (0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1):
    gamma = gt / tstar
    ts, EN, IC = run(gamma, 1.3 * tstar)
    m = ts > 0.7 * tstar; k = np.argmax(np.where(m, EN, -9))
    print(f"h={h:g} gamma*t* = {gt:<5}: max E_N = {EN[k]:.3f}, I_c = {IC[k]:+.3f} at t = {ts[k]:.1f}", flush=True)
