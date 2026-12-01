# 🧮 1. Orbital Generation

This stage computes the reference orbitals and all grid quantities used for training and evaluating the NN-LMF functionals.
Each molecule is an independent job. For every grid point it writes the semilocal density ingredients, the exact exchange (EXX) energy density and the MP2 correlation energy density.

### `coulomb_densities.py`

Driver script, one molecule per run. It sets up and runs the PySCF calculation:

- **Reference SCF:** PBE60 orbitals (60 % HF + 40 % PBE exchange, PBE correlation)
  - RKS for closed shell, UKS for open shell systems
  - RI-JK by default, `--exact_scf` for conventional J/K
- **Basis sets:** orbital basis as given in the molecule block
  - auxiliary basis for the density-fitted MP2 via `--auxbasis`
  - automatic fallback to the PySCF MP2-fit basis for elements the requested basis does not cover
- **Integration grid:** Turbomole-style TBM grid by default (`--grid tbm`)
  - level from the Turbomole control file or `--grid_level`
  - PySCF grid as an option (`--grid pyscf`)
  - the SCF and all output densities use the same grid
- **Batch processing:** grid evaluation in batches with configurable memory caps (`--batch`, `--target_mb`, `--work_mb`, `--p_block`)
- **Memory:** PySCF memory set automatically from the SLURM allocation

> **Note:** The script is a template. The job generator inserts the molecule (`mol = gto.M(...)`), its label and the grid level, and copies `coulomb_local.py` and `turbomole_grid.py` into each run directory.

### `coulomb_local.py`

Numerical routines for the energy densities on the grid:

- **Exact exchange (EXX)** energy density, spin resolved
- **MP2 correlation energy density** in the Coulomb hole gauge, density fitted (RI)
  - the response tensor Y is built once from the DF three-index integrals
  - its grid integral reproduces E(DF-MP2) with the same auxiliary basis up to the quadrature error, printed as a check
  - optional split into opposite spin and same spin parts
  - optional orbital localization with screening
- **Density features:** spin densities, gradient invariants and kinetic energy densities
- **Exact reference:** the non density-fitted MP2 energy density implementation, kept for small molecules

These quantities are later combined with the semilocal components to build the training and evaluation datasets.

### `turbomole_grid.py`

Turbomole-style TBM_G1 to TBM_G7 integration grids for PySCF (Treutler/Ahlrichs radial grids, Lebedev-type angular grids, Becke partitioning), so that the PySCF results use the same grids as the Turbomole reference calculations.

### Output per molecule

| File | Content |
|------|---------|
| `{label}_coulomb_ri_grid.txt` | 11 columns per grid point: `rho_a rho_b gaa gab gbb tau_a tau_b exx_a exx_b q_mp2 e_mp2_per_electron` |
| `{label}_coulomb_ri_weights.txt` | Grid weights, same order as the grid file |
| `{label}_coulomb_ri_energies.txt` | SCF energy, E(DF-MP2), grid integrals, E_x(HF), Grid minus E(DF-MP2), E_xc of the SCF, E_bare, SCF convergence flag |
| `{label}_coulomb_ri_os_ss.txt` | Opposite spin and same spin MP2 densities (omitted with `--no_split`) |
| `profile_{label}_coulomb_ri.txt` | Timing and memory profile of all stages |

If an auxiliary basis is set explicitly, `_aux-{auxbasis}` is appended to the file names.

### Example

```bash
# inside a prepared per-molecule run directory
python coulomb_densities.py --auxbasis def2-qzvpp-ri --grid tbm
```

### Requirements

- Python 3
- NumPy
- SciPy
- PySCF



## 📊 3. Evaluation

This part performs the post-SCF evaluation of the trained functionals on the benchmark test sets.
EXX and MP2 are **not** recomputed: the exact exchange and MP2 correlation energy densities are read from the grid files of the orbital generation stage (section 1). Only the neural network, the semilocal parts and the grid integrals are evaluated, so each molecule takes seconds to minutes on a single CPU.

### `evaluate_functional.py`

Main script, one molecule per run. It

- reads the precomputed grid data of one molecule (`*_grid.txt`, `*_weights.txt`, `*_energies.txt`)
- evaluates the two local mixing functions f<sub>x</sub> and f<sub>MP2</sub> with the trained network (`nn_lmf.py`), spin symmetrized
- computes PBE exchange and B97 correlation on the grid (`dft.py`)
- combines everything into the doubly local double hybrid and integrates it:

```
e_xc = (1 - f_x) e_x^PBE + f_x e_x^HF + (1 - f_MP2) e_c^B97 + f_MP2 e_c^MP2
E_tot = E_bare + ∫ e_xc dr
```

where `E_bare` is the PBE60 SCF energy without its exchange-correlation part.

It calls:

- **`nn_lmf.py`**: builds the network (7 semilocal input features, 3 hidden layers of 128 GELU units, 2 sigmoid outputs) and loads the trained weights and biases of the n-LMFs
- **`dft.py`**: semilocal exchange-correlation energy densities in TensorFlow: PBE exchange and B95/B97 correlation (with the chosen parameters), plus the full local hybrid expression used in training

### Output per molecule

| File | Content |
|------|---------|
| `energies_nn.csv` | `E_xc_NN`, `E_tot_NN`, `E_MP2_int` (one row appended per run) |
| SLURM log | contains the line `E_tot(NN) : ...` |

The total energies are then combined into reaction energies and compared with the reference values of each test set.

### Example

```bash
python3 evaluate_functional.py \
    --src_dir  /path/to/orbitals/density_jobs/BH76/nh3 \
    --out_dir  /path/to/evaluation/density_jobs/BH76/nh3 \
    --weights_base ./weights_epoch \
    --weights_suffix 800
```

The weight files `weights_epoch_exx_800` and `weights_epoch_mp2_800`, `nn_lmf.py` and `dft.py` must be in the working directory.

### Requirements

- Python 3
- NumPy
- TensorFlow
