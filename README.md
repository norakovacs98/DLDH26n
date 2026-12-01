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
