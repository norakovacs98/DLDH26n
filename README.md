🧮 1. Orbital Generation

This stage computes the reference orbitals and all grid quantities that are used for training and evaluating the NN-LMF functionals. Each molecule is an independent job; for every grid point it writes the semilocal density ingredients, the exact exchange energy density and the MP2 correlation energy density.

coulomb_densities.py Driver script, one molecule per run. It sets up and runs the PySCF calculation:
Reference SCF with PBE60 orbitals (60 % HF + 40 % PBE exchange, PBE correlation), RKS for closed shell and UKS for open shell systems, with RI-JK by default (--exact_scf for conventional J/K)
Basis sets as given in the molecule block; auxiliary basis for the density-fitted MP2 via --auxbasis (with automatic fallback to the PySCF MP2-fit basis for elements the requested basis does not cover)
Integration grid: Turbomole-style TBM grid by default (--grid tbm, level from the Turbomole control file or --grid_level), the PySCF grid as an option (--grid pyscf). The SCF and all output densities use the same grid.
Batch-based evaluation on the grid with configurable memory caps (--batch, --target_mb, --work_mb, --p_block), and automatic PySCF memory setting from the SLURM allocation
The script is a template: the job generator inserts the molecule (mol = gto.M(...)), its label and the grid level, and copies coulomb_local.py and turbomole_grid.py into each run directory.
coulomb_local.py Numerical routines for the energy densities on the grid:
Exact exchange (EXX) energy density, spin resolved
MP2 correlation energy density in the Coulomb hole gauge, density fitted (RI). The response tensor Y is built once from the DF three-index integrals; its grid integral reproduces E(DF-MP2) with the same auxiliary basis up to the quadrature error, which is printed as a check. Optional split into opposite spin and same spin parts, and optional orbital localization with screening.
Spin densities, gradient invariants and kinetic energy densities
The exact (non density-fitted) MP2 energy density implementation, kept as a reference for small molecules
These quantities are later combined with the semilocal components to build the training and evaluation datasets.
turbomole_grid.py Turbomole-style TBM_G1 to TBM_G7 integration grids for PySCF (Treutler/Ahlrichs radial grids, Lebedev-type angular grids, Becke partitioning), so that the PySCF results use the same grids as the Turbomole reference calculations.
Output per molecule
File	Content
<label>_coulomb_ri_grid.txt	11 columns per grid point: rho_a rho_b gaa gab gbb tau_a tau_b exx_a exx_b q_mp2 e_mp2_per_electron
<label>_coulomb_ri_weights.txt	Grid weights, same order
<label>_coulomb_ri_energies.txt	SCF energy, E(DF-MP2), grid integrals, E_x(HF), Grid − E(DF-MP2), E_xc of the SCF, E_bare, SCF convergence flag
<label>_coulomb_ri_os_ss.txt	Opposite spin and same spin MP2 densities (omitted with --no_split)
profile_<label>_coulomb_ri.txt	Timing and memory profile of all stages

If an auxiliary basis is set explicitly, _aux-<auxbasis> is appended to the file names.

Example
bash
# inside a prepared per-molecule run directory
python coulomb_densities.py --auxbasis def2-qzvpp-ri --grid tbm

Requirements: Python 3, NumPy, SciPy, PySCF.
