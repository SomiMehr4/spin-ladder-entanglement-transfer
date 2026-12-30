"""Convergence of the disorder average with the number of realizations (N=3, h=20, J disorder)."""
import numpy as np
from disorder import H_dis, ref_test
N, g, d, h = 3, 1.0, 0.5, 20
ts = np.linspace(0, 6 * h, 1500)
for dl in (0.02, 0.05):
    rng = np.random.default_rng(123); v = []
    for rep in range(300):
        EN, IC = ref_test(H_dis(N, h, g, d, rng, dl, 0, 0), N, ts); v.append(EN.max())
    v = np.array(v)
    print(f"delta={dl}: mean of max E_N over 30/100/200/300 realizations = " + " / ".join(f"{v[:n].mean():.3f}+-{v[:n].std()/np.sqrt(n):.3f}" for n in (30, 100, 200, 300)), flush=True)
