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
| `fidelity_scan.py` | Best average fidelity after a local correction, N = 3 to 7 | Tables I, II | 15 to 25 min |
| `scan_N67.py` | Longer ladders, N = 6 and 7 (`python3 scan_N67.py 6 3000`) | Table II | 10 to 40 min |
| `middle_diag.py` | Correlations inside the free mediating rungs | Sec. VI | 1 to 2 min |
| `fix_ground.py` | Inner section prepared in its own ground state | Sec. VI, Table II | about 10 min |
| `disorder.py` | Static disorder in J, h and Delta | Fig. 5 | 5 to 10 min |
| `dephasing.py` | Local pure dephasing (Lindblad), N = 3 (`python3 dephasing.py 20`) | Sec. VII | about 15 min |
| `make_figs.py` | Makes all figures in `figs/` (run after the data scripts) | Figs. 1 to 5 | < 1 min |

Times are for a standard laptop. The N = 7 calculations need about 3 GB of memory.

## Conventions

- Sites 1..2N, rung n = sites (2n-1, 2n); both legs are coupled.
- |0> is spin down, the ground state of the field term.
- The anisotropy Delta is called `d` in the code.

## License

MIT License, see `LICENSE`.
