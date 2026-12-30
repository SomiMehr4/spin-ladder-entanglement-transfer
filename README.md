# Resonant genuine entanglement transfer through a two-leg spin ladder

Code for the paper

> S. Ghanavati, A. Sabour, and S. Mehrabankar,
> *Resonant genuine entanglement transfer through a two-leg spin ladder: separating transfer from local generation* (2027).

All results are obtained by exact diagonalization of a two-leg spin-1/2 ladder with anisotropic XYZ couplings and a magnetic field on the mediating rungs. Genuine transfer is detected with a reference-qubit test: the first rung is maximally entangled with a two-qubit reference R, and we compute the logarithmic negativity E_N(R:N) and the coherent information I_c between R and the last rung.

## Requirements

Python 3.9 or newer with `numpy`, `scipy` and `matplotlib`:

```
pip install -r requirements.txt
```

## Files

Core modules

| File | Content |
|---|---|
| `ladder.py` | Hamiltonian, full-space exact diagonalization, concurrence, purity, reference test (reference implementation) |
| `ladder_fast.py` | Fast version using the two parity sectors and a real Hamiltonian (N up to 7), Choi states, best local correction |
| `heff.py` | Exact effective Hamiltonian of the two terminal rungs (des Cloizeaux construction) |

Scripts (run from this folder)

| Script | What it computes | Paper | Time |
|---|---|---|---|
| `val_fast.py` | Checks `ladder_fast.py` against `ladder.py` (agreement about 1e-11) | App. B | < 1 min |
| `figdata_N3.py` | Data for Figs. 2 and 4 (local generation, reference test, collapse onto the resonant model) | Figs. 2, 4 | 1 to 2 min |
| `sender_loss.py` | E_N(R:1) of the sender and rung-1 purity (run after `figdata_N3.py`) | Sec. III B, Fig. 2b | < 1 min |
| `gd_scan.py` | Scan of Delta for several g (N=3, h=50) | Fig. 3a | 2 to 3 min |
| `pert_N3.py` | Second-order effective Hamiltonian and transfer time t*/h | Sec. IV C | < 1 min |
| `pert_structure.py` | Resonant couplings, Eq. (7) | Sec. IV C | < 1 min |
| `long_window.py`, `long_window2.py` | Long time windows (up to 1.5e5 / J) for N = 4 to 7; save `long_*.npy` | Table I | 30 to 60 min |
| `firstpeak_table.py` | **All rows of Table I.** Values at the first maximum of E_N above 1.5 (E_N, I_c, I_c optimized over inputs, best fidelity); for the two N = 7 barrier rows, E_N and I_c maximized independently, with I_c^opt and F at the maximum of I_c. Run `python3 firstpeak_table.py` for all rows, or `python3 firstpeak_table.py 7` for one N. Uses the stored long-window data in `data/` | Table I | 30 to 60 min |
| `n7b20.py` | Separate check of the N = 7 barrier h = 20J row (also done by `firstpeak_table.py`) | Table I | about 10 min |
| `ic_inputs.py` | Coherent information optimized over input states at the largest maxima, N = 6 and 7 (`python3 ic_inputs.py second` for N = 4 to 6) | Sec. VI | 20 to 30 min |
| `fid_convergence.py` | Convergence of the best local correction (3, 20, 100 random starts) and upper bound | Sec. V | about 5 min |
| `fidelity_scan.py`, `scan_N67.py` | Earlier scans with shorter windows (kept for reference) | | 10 to 40 min |
| `middle_diag.py` | Correlations inside the free mediating rungs | Sec. VI | 1 to 2 min |
| `fix_ground.py` | Inner section prepared in its own ground state (not used in the final paper) | | about 10 min |
| `disorder.py` | Static disorder in J, h and Delta separately, 100 realizations (`python3 disorder.py 100`), also E_N at the fixed clean transfer time | Fig. 5 | about 40 min |
| `disorder_convergence.py` | Disorder average with 30, 100, 200 and 300 realizations | Sec. VII | about 10 min |
| `icopt_convergence.py` | Convergence of the coherent information optimized over input states | App. B | 10 to 15 min |
| `dephasing.py` | Local pure dephasing (Lindblad), N = 3, nine dephasing rates (`python3 dephasing.py 20`) | Sec. VII | about 30 min |
| `make_figs.py` | Makes all figures in `figs/` (run after the data scripts) | Figs. 1 to 5 | < 1 min |

Times are for a standard laptop. The N = 7 calculations need about 3 GB of memory each; run them one at a time.


## Stored data

The folder `data/` contains the intermediate results used in the paper, so that the tables and figures can be checked without rerunning the long calculations:

- `long_N*_*.npy`: time series (t, E_N, I_c) of the long-window runs for N = 4 to 7 (rows 1 to 3 of each file);
- `disorder_h*_*.npy`: disorder averages for Fig. 5 (columns: delta, mean max E_N, s.d., mean I_c, s.e., mean E_N at the fixed clean time, its s.d.);
- `figdata_N3.npz`: data for Figs. 2 and 4;
- `outputs/`: the text output of each script as obtained for the paper.

Scripts that need these files look first in the main folder and then in `data/`.

## Conventions

- Sites 1..2N, rung n = sites (2n-1, 2n); both legs are coupled.
- |0> is spin down, the ground state of the field term.
- The anisotropy Delta is called `d` in the code.

## License

MIT License, see `LICENSE`.
