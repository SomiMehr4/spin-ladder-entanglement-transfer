"""Scan of the anisotropy Delta for several g (N=3, h=50): max of E_N(R:N) over t <= 10 h.
Writes gd_scan_fine_N3.txt, used by make_figs.py (Fig. 3a)."""
import numpy as np
from ladder import Ladder
h = 50.0; ts = np.linspace(0, 10 * h, 1500)
lines = ["N=3, h=50, max over t<=10h: E_N / I_c / t at max"]
for g in (0.0, 0.5, 0.75, 1.0):
    parts = []
    for d in (0.4, 0.45, 0.48, 0.5, 0.52, 0.55, 0.6):
        EN, IC = Ladder(3, h=h, d=d, g=g).reference_test(ts); k = int(EN.argmax())
        parts.append(f"d={d:g}:{EN[k]:.3f}/{IC[k]:+.2f}@{ts[k]:.0f}")
    lines.append(f"g={g:g}: " + "  ".join(parts)); print(lines[-1], flush=True)
open("gd_scan_fine_N3.txt", "w").write("\n".join(lines) + "\n")
