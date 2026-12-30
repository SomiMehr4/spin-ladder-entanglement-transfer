import numpy as np, re, matplotlib
import os
def _p(f):
    """Use the file in this folder if present, otherwise the stored copy in data/."""
    return f if os.path.exists(f) else os.path.join("data", f)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import os
OUT = "figs/"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.2, "mathtext.fontset": "cm"})
W1 = 3.4
C = ["#1f4e79", "#c0504d", "#2e8b57", "#8064a2", "#e08a00"]

# ---------------- Fig 1: schematic ----------------
fig, ax = plt.subplots(figsize=(W1, 1.75)); ax.set_xlim(-1.6, 5.6); ax.set_ylim(-0.95, 1.55); ax.axis("off")
xs = np.arange(5)
for x in xs:
    if 0 < x < 4:
        ax.add_patch(FancyBboxPatch((x - 0.28, -0.32), 0.56, 1.64, boxstyle="round,pad=0.02", fc="#fde9d9", ec="none"))
for y in (0, 1):
    ax.plot(xs, [y] * 5, color="0.35", lw=1.4, zorder=1)
for x in xs:
    ax.plot([x, x], [0, 1], color=C[0] if x in (0, 4) else "0.35", lw=2.2 if x in (0, 4) else 1.4, zorder=1)
    for y in (0, 1):
        ax.add_patch(Circle((x, y), 0.13, fc=C[0] if x in (0, 4) else "white", ec="k", lw=0.8, zorder=3))
ax.text(2, 1.42, r"field $h\,\sigma^z$ on mediating rungs", ha="center", fontsize=7.5, color=C[1])
ax.text(0, -0.62, "rung 1", ha="center", fontsize=7.5); ax.text(4, -0.62, "rung $N$", ha="center", fontsize=7.5)
ax.text(2, -0.62, r"$\cdots$ rungs $2..N\!-\!1$ $\cdots$", ha="center", fontsize=7.5)
ax.text(0.5, 0.5, r"$J_\perp$", fontsize=7.5, va="center"); ax.text(2.5, 1.12, r"$J_\parallel$", fontsize=7.5)
ax.add_patch(FancyBboxPatch((-1.45, 0.2), 0.55, 0.6, boxstyle="round,pad=0.03", fc="#e2efda", ec="k", lw=0.8))
ax.text(-1.175, 0.5, "$R$", ha="center", va="center", fontsize=9)
ax.annotate("", xy=(-0.15, 0.5), xytext=(-0.88, 0.5), arrowprops=dict(arrowstyle="<->", lw=0.9, ls="--"))
ax.text(-0.52, 0.62, r"$|\Phi\rangle$", fontsize=7.5, ha="center")
fig.savefig(OUT + "fig1_schematic.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 2: local generation vs transfer ----------------
D = np.load(_p("figdata_N3.npz"))
fig, axs = plt.subplots(2, 1, figsize=(W1, 4.5))
ax = axs[0]
ax.plot(D["ts_s"], D["C00_legs1"][:, 2], color=C[0], label="legs on")
ax.plot(D["ts_s"], D["C00_legs0"][:, 2], "--", color=C[1], label="legs off (isolated rung)")
ax.plot(D["ts_s"], D["C00_legs1"][:, 1], color="0.5", lw=0.9, label="mediating rung")
ax.set_xlabel(r"$J t$"); ax.set_ylabel(r"$C_N$"); ax.set_ylim(-0.03, 1.12)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=6.8, handlelength=1.6); ax.text(0.025, 0.95, "(a)", transform=ax.transAxes, va="top", fontsize=9)
ax = axs[1]; th = D["ts_l"] / 20
ax.plot(th, D["EN_legs1"], color=C[0], label=r"$E_N(R{:}N)$, legs on")
ax.plot(th, D["IC_legs1"], color=C[2], label=r"$I_c(R\rangle N)$, legs on")
ax.plot(th, D["EN1_legs1"], "-.", color=C[3], label=r"$E_N(R{:}1)$ (sender), legs on")
ax.plot(th, D["EN_legs0"], "--", color=C[1], label=r"$E_N(R{:}N)$, legs off")
ax.axhline(0, color="0.7", lw=0.6)
ax.set_xlabel(r"$J^2 t/h$"); ax.set_ylabel("bits"); ax.set_ylim(-2.1, 2.7)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.28), frameon=False, ncol=2, fontsize=6.8, handlelength=1.8, columnspacing=1.0); ax.text(0.025, 0.95, "(b)", transform=ax.transAxes, va="top", fontsize=9)
fig.tight_layout(); fig.savefig(OUT + "fig2_local_vs_transfer.pdf"); plt.close(fig)

# ---------------- Fig 3: resonance ----------------
txt = open("gd_scan_fine_N3.txt").read().splitlines()[1:]
fig, axs = plt.subplots(2, 1, figsize=(W1, 3.9))
ax = axs[0]
for i, line in enumerate(txt):
    g = float(line.split(":")[0].split("=")[1])
    pts = re.findall(r"d=([\d.]+):([\d.]+)/([+-][\d.]+)@", line)
    d = [float(p[0]) for p in pts]; en = [float(p[1]) for p in pts]
    ax.plot(d, en, "o-", ms=3, color=C[i], label=f"$g={g:g}$")
ax.axvline(0.5, color="0.6", lw=0.6, ls=":"); ax.set_xlabel(r"$\Delta$"); ax.set_ylabel(r"max $E_N(R{:}N)$")
ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7, handlelength=1.2, columnspacing=0.8); ax.text(0.025, 0.95, "(a)", transform=ax.transAxes, va="top", fontsize=9)
ax = axs[1]; dd = np.linspace(0, 1, 200); g = 1.0; Jr = Jl = 1.0
Ap = dd * Jr + np.sqrt(4 * dd**2 * Jl**2 + g**2 * Jr**2); Am = dd * Jr - np.sqrt(4 * dd**2 * Jl**2 + g**2 * Jr**2)
Bp = -dd * Jr + Jr; Bm = -dd * Jr - Jr
for y, lab, c in [(Ap, "$A_+$", C[0]), (Bp, "$B_+$", C[2]), (Am, "$A_-$", C[0]), (Bm, "$B_-$", C[3])]:
    ax.plot(dd, y, color=c); ax.text(1.01, y[-1], lab, fontsize=7.5, va="center", color=c)
ax.plot(dd, (Ap - Bp) - (Bp - Am), "--", color=C[1], label=r"$(A_+\!-\!B_+)-(B_+\!-\!A_-)$")
ax.axvline(0.5, color="0.6", lw=0.6, ls=":"); ax.axhline(0, color="0.8", lw=0.5)
ax.set_xlabel(r"$\Delta$"); ax.set_ylabel(r"end-rung levels $/J$"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.15, 1.0))
ax.text(0.025, 0.95, "(b)", transform=ax.transAxes, va="top", fontsize=9)
fig.tight_layout(); fig.subplots_adjust(right=0.88); fig.savefig(OUT + "fig3_resonance.pdf"); plt.close(fig)

# ---------------- Fig 4: collapse onto the secular model ----------------
fig, ax = plt.subplots(figsize=(W1, 2.2))
for i, h in enumerate((20, 50, 200)):
    ax.plot(D[f"col_t_h{h}"], D[f"col_EN_h{h}"], color=C[i], lw=1.0, alpha=0.85, label=f"exact, $h={h}J$")
ax.plot(D["sec_tau"], D["sec_EN"], "k--", lw=1.0, label="second-order resonant model")
ax.set_xlabel(r"$J^2 t/h$"); ax.set_ylabel(r"$E_N(R{:}N)$"); ax.set_xlim(0, 6); ax.set_ylim(0, 2.0)
ax.legend(frameon=False, loc="lower right"); fig.tight_layout(); fig.savefig(OUT + "fig4_collapse.pdf"); plt.close(fig)

# ---------------- Fig 5: disorder ----------------
fig, ax = plt.subplots(figsize=(W1, 3.1))
for i, h in enumerate((20, 50)):
    for kind, ls, m, lab in (("J", "-", "o", "$J$"), ("d", "--", "s", r"$\Delta$"), ("h", ":", "^", "$h$")):
        r = np.load(_p(f"disorder_h{h}_{kind}.npy")); x = np.where(r[:, 0] == 0, 1e-3, r[:, 0])
        ax.errorbar(x, r[:, 1], yerr=r[:, 4], fmt=m + ls, ms=3, color=C[i], capsize=1.5, label=f"$h={h}J$, " + lab + " disorder")
ax.set_xscale("log"); ax.set_xlabel(r"disorder strength $\delta$ (first point: $\delta=0$)"); ax.set_ylabel(r"$\langle\max E_N\rangle$")
ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=2); fig.tight_layout(); fig.savefig(OUT + "fig5_disorder.pdf"); plt.close(fig)
print("figures done")
