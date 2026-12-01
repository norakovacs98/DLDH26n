#!/usr/bin/env python
# coulomb_densities.py
#
# =====================================================================
#  Orbital generation driver: MP2 (Coulomb hole gauge) and exact
#  exchange energy densities on PBE60 orbitals, one molecule per run
# =====================================================================
#
# Overview
# --------
# For a single molecule this script
#   1. runs a PBE60 SCF (0.60 HF + 0.40 PBE exchange, PBE correlation),
#      RKS for closed shells and UKS for open shells,
#   2. builds the density-fitted (RI) MP2 response tensor Y
#      (coulomb_local.build_coulomb_Y),
#   3. evaluates the MP2 correlation energy density in the Coulomb hole
#      gauge on the integration grid (coulomb_local.eval_coulomb_density_batched),
#   4. evaluates the semilocal density features (spin densities, gradient
#      invariants, kinetic energy densities) on the same grid,
#   5. evaluates the exact exchange (EXX) energy density on the same grid,
#   6. writes everything to plain text files that are read by the
#      NN-LMF training and evaluation pipeline.
#
# The numerical work is done in coulomb_local.py; this file only sets up
# the calculation, calls the routines, prints diagnostics and writes the
# output files.
#
# Template usage
# --------------
# This file is a TEMPLATE. It does not contain a molecule. The job
# generator (generate_ecp_ri.py) copies it into every per-molecule run
# directory and replaces three placeholders (search for MOL_BLOCK,
# LABEL_BLOCK and GRID_BLOCK, written with a leading and trailing double
# underscore) with
#   * the hardcoded  mol = gto.M(...)  block (geometry, basis, charge, spin),
#   * the molecule label used in all output file names,
#   * the TBM grid level read from the gridsize of the Turbomole control file.
# Running the unmodified template directly fails, because mol is None.
#
# coulomb_local.py and turbomole_grid.py must be present in the same run
# directory (generate_ecp_ri.py copies them there).
#
# Example (inside a prepared run directory):
#   python coulomb_densities.py --auxbasis def2-qzvpp-ri --grid tbm
#
# Integration grid
# ----------------
# By default the SCF and all output densities use the Turbomole-style
# TBM_G grid of turbomole_grid.py (Artur). The level is taken from the
# gridsize of the Turbomole control file. --grid pyscf --grid_level 1
# reproduces the older PySCF level 1 grid. The SCF and the densities
# always share the same grid, so the grid integrals of the densities are
# consistent with the SCF quadrature.
#
# Physics (as implemented in coulomb_local.py)
# --------------------------------------------
#   q(r)    = sum_iajb phi_i(r) phi_a(r) J_jb(r) F_iajb
#   J_jb(r) = Coulomb potential of the pair density phi_j phi_b,
#             approximated by density fitting
#   int q(r) dr = E(DF-MP2) with the same auxiliary basis, up to the
#                 integration grid error.
# The printed check value is therefore  Grid - E(DF-MP2).
#
# Output files
# ------------
#   <prefix>_grid.txt      11 columns per grid point:
#                          rho_a rho_b gaa gab gbb tau_a tau_b exx_a exx_b
#                          q_mp2 e_mp2_per_electron
#                          (q_mp2 is the TOTAL density, OS + SS)
#   <prefix>_weights.txt   grid weights, one per line, same order
#   <prefix>_energies.txt  9 columns; column 2 is E(DF-MP2), column 6 is
#                          Grid - E(DF-MP2), last column SCF_converged
#   <prefix>_os_ss.txt     2 columns, q_os and q_ss on the same grid
#                          (q_os + q_ss = q_mp2); omitted with --no_split
#   profile_<label>_coulomb_ri[_aux-<auxbasis>].txt
#                          timing and memory profile of all stages
# <prefix> defaults to <label>_coulomb_ri, plus _aux-<auxbasis> if an
# auxiliary basis was requested explicitly.
#
# Replaces the older densities_coulomb_ri.py. The output files have the
# same names and layout, so auxiliary_functions.py, calc.py and
# checks_ri.py read them unchanged.

import argparse
import numpy as np
from pyscf import gto, dft
from coulomb_local import (
    build_coulomb_Y, eval_coulomb_density_batched, eval_features_batched,
    exx_density_batched, coulomb_memory_estimate,
    Timer, current_rss_mb, peak_rss_mb, log,
)

# ---------------------------------------------------------------------
# 0. Command-line arguments
#
# Same flags as densities_coulomb_ri.py. --k_block is still accepted so
# that existing submit scripts keep working, but it has no effect any
# more (the pair block size is set by --work_mb). New: --screen_tol.
#
# Memory related flags, in short:
#   --p_block    size of the AO three-index integral block (Y build)
#   --work_mb    size of the pair block temporaries (Y build)
#   --target_mb  size of the per batch grid arrays (grid and EXX stages)
#   --no_split   drop the separate opposite spin tensor (saves o*v*naux)
#   --max_memory_mb   PySCF max_memory, decides in-core or on-disk RI-JK
# ---------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="RI Coulomb hole gauge MP2 and EXX energy densities on "
                "PBE0 orbitals, single hardcoded molecule.")
parser.add_argument('--batch', type=int, default=10_000,
                    help='requested grid points per batch (default: 10000); '
                         'capped automatically from --target_mb')
parser.add_argument('--auxbasis', type=str, default=None,
                    help='auxiliary basis for the DF integrals. Default '
                         "(None) uses PySCF's MP2-fit basis via "
                         'df.addons.make_auxbasis(mol, mp2fit=True).')
parser.add_argument('--k_block', type=int, default=None,
                    help='ignored, kept for compatibility with existing '
                         'submit scripts (use --work_mb)')
parser.add_argument('--p_block', type=int, default=100,
                    help='auxiliary-function block size for the '
                         'three-index integrals (default: 100); the AO '
                         'integral block needs about 1.5*p_block*nao^2*8 '
                         'bytes, lower it for very large basis sets')
parser.add_argument('--work_mb', type=float, default=256,
                    help='cap (MB) for the pair block temporaries of the '
                         'response (default: 256); minimum one pair. Not a '
                         'total memory limit.')
parser.add_argument('--target_mb', type=float, default=1000,
                    help='cap (MB) for the per batch grid intermediates '
                         '(Coulomb potentials and int1e_grids for EXX)')
parser.add_argument('--no_split', action='store_true',
                    help='do not keep the separate opposite spin Y tensor; '
                         'saves memory, writes only the total q_mp2 and no '
                         '_os_ss.txt file')
parser.add_argument('--screen_tol', type=float, default=0.0,
                    help='screening threshold for the grid stage (default: '
                         '0 = no screening, exact RI result). A value > 0 '
                         'Boys-localizes the occupied orbitals and skips '
                         'occupied orbitals whose contribution is below the '
                         'threshold at every point of a batch; the '
                         'integrated error bound is printed.')
parser.add_argument('--profile_out', type=str, default=None,
                    help='where to write the timing/memory summary '
                         '(default: profile_<label>_coulomb_ri.txt)')
parser.add_argument('--out_prefix', type=str, default=None,
                    help='prefix for the output data files '
                         '(default: <label>_coulomb_ri)')
parser.add_argument('--exact_scf', action='store_true',
                    help='use conventional (non-density-fitted) J/K '
                         'for the PBE0 SCF instead of the default RI-JK')
parser.add_argument('--scf_df_outcore', action='store_true',
                    help='force the SCF-level density-fitting integrals '
                         'to disk instead of holding them in memory')
# integration grid for the SCF AND for all output densities (same grid)
parser.add_argument('--grid', choices=('tbm', 'pyscf'), default='tbm',
                    help="'tbm' (default): Turbomole-style TBM_G grid from "
                         "turbomole_grid.py (Artur), level from --grid_level "
                         "or TBM_LEVEL (set by generate_ecp_ri.py from the "
                         "gridsize of the Turbomole control file). 'pyscf': "
                         "PySCF's own grid, mf.grids.level = --grid_level "
                         "(default 1, the old behaviour)")
parser.add_argument('--grid_level', type=int, default=None,
                    help='grid level; overrides TBM_LEVEL for --grid tbm '
                         '(1..7), PySCF grid level for --grid pyscf')
parser.add_argument('--max_memory_mb', type=float, default=None,
                    help='PySCF max_memory in MB. Default: 75 %% of the '
                         'SLURM allocation (SLURM_MEM_PER_NODE or '
                         'SLURM_MEM_PER_CPU * SLURM_CPUS_PER_TASK), else '
                         "PySCF's default (4000 MB). Decides whether the "
                         'RI-JK integrals of the SCF are held in memory '
                         '(about 210 GB for C60/def2-QZVP) or written to a '
                         'temporary file on disk.')
args = parser.parse_args()

# short aliases for the most used options
BATCH = args.batch
P_BLOCK = args.p_block
SPLIT = not args.no_split          # keep the OS/SS split unless --no_split
SCREEN_TOL = args.screen_tol       # 0 = exact (unscreened) grid evaluation
if args.k_block is not None:
    print("NOTE: --k_block is ignored by this version; the pair block size "
          "is set by --work_mb.")

# ---------------------------------------------------------------------
# 1. Molecule label and mol object (injected by generate_ecp_ri.py)
#
# The three "X = None  # placeholder" lines below are replaced textually
# by the job generator. The fallbacks only apply if a placeholder was
# not filled in.
# ---------------------------------------------------------------------
MOL_LABEL = None  # __LABEL_BLOCK__
if MOL_LABEL is None:
    MOL_LABEL = "molecule"

# replaced by the hardcoded  mol = gto.M(atom=..., basis=..., charge=...,
# spin=..., ecp=...)  block of this molecule
mol = None  # __MOL_BLOCK__

# TBM grid level read from the gridsize of the Turbomole control file
# (injected by generate_ecp_ri.py; 'm4' -> 4, GM staging is not
# implemented, so the final grid is used for the whole SCF)
TBM_LEVEL = None  # __GRID_BLOCK__
if TBM_LEVEL is None:
    TBM_LEVEL = 3

# Grid level actually used: --grid_level wins, otherwise TBM_LEVEL for
# the TBM grid and level 1 for the PySCF grid. GRID_TAG is only used for
# printing and for the profile header.
if args.grid == 'tbm':
    GRID_LEVEL = args.grid_level if args.grid_level is not None else TBM_LEVEL
else:
    GRID_LEVEL = args.grid_level if args.grid_level is not None else 1
GRID_TAG = f"TBM_G{GRID_LEVEL}" if args.grid == 'tbm' else f"pyscf_level{GRID_LEVEL}"

# ---------------------------------------------------------------------
# 1a. PySCF max_memory from the SLURM allocation
#
# PySCF's default (4000 MB) sends the RI-JK integrals of every larger
# molecule to a temporary file (lib.param.TMPDIR), which for C60 is
# about 210 GB of disk and one full read of that file per SCF cycle.
# 75 % of the allocation leaves room for the integral buffers and the
# Python process itself.
#
# Priority: --max_memory_mb > SLURM_MEM_PER_NODE >
#           SLURM_MEM_PER_CPU * SLURM_CPUS_PER_TASK > PySCF default.
# ---------------------------------------------------------------------
import os as _os
if args.max_memory_mb is not None:
    mol.max_memory = args.max_memory_mb
else:
    _slurm_mb = None
    if _os.environ.get('SLURM_MEM_PER_NODE'):
        _slurm_mb = float(_os.environ['SLURM_MEM_PER_NODE'])
    elif _os.environ.get('SLURM_MEM_PER_CPU') and _os.environ.get('SLURM_CPUS_PER_TASK'):
        _slurm_mb = (float(_os.environ['SLURM_MEM_PER_CPU'])
                     * float(_os.environ['SLURM_CPUS_PER_TASK']))
    if _slurm_mb is not None:
        mol.max_memory = 0.75 * _slurm_mb
print(f"PySCF max_memory      = {mol.max_memory:.0f} MB")

# ---------------------------------------------------------------------
# 1b. Auxiliary basis coverage check
#
# If the requested --auxbasis has no entry for some element of this
# molecule (known: I, Sb, Bi, Te, Pb for def2-*-ri), the request is
# dropped for the whole system and PySCF's default MP2-fit auxbasis is
# used instead (auto-generated even-tempered fit for the missing
# elements, proper def2-*-ri set for the rest). Decision of 2026-08.
#
# The fallback is recorded in the stdout, the profile file and the
# SUMMARY line, so affected molecules can be identified afterwards.
# ---------------------------------------------------------------------
EFFECTIVE_AUXBASIS = args.auxbasis
AUXBASIS_FALLBACK_REASON = None

if args.auxbasis is not None:
    from pyscf.gto import basis as _pyscf_basis
    missing_elements = []
    for elem in sorted(set(mol.elements)):
        try:
            _pyscf_basis.load(args.auxbasis, elem)
        except Exception:
            missing_elements.append(elem)
    if missing_elements:
        AUXBASIS_FALLBACK_REASON = (
            f"requested auxbasis '{args.auxbasis}' has no entry for "
            f"{', '.join(missing_elements)} in this molecule")
        print(f"WARNING: {AUXBASIS_FALLBACK_REASON}; dropping --auxbasis "
              f"for this system and using PySCF's default MP2-fit "
              f"auxbasis instead.")
        EFFECTIVE_AUXBASIS = None

# output file names carry the auxiliary basis if one was used explicitly
AUXTAG = f"_aux-{EFFECTIVE_AUXBASIS}" if EFFECTIVE_AUXBASIS else ""
PROFILE_OUT = args.profile_out or f'profile_{MOL_LABEL}_coulomb_ri{AUXTAG}.txt'
OUT_PREFIX = args.out_prefix or f'{MOL_LABEL}_coulomb_ri{AUXTAG}'

# list of (stage name, Timer) pairs for the final profile table
stages = []

# ---------------------------------------------------------------------
# 2. PBE60 SCF (.60*HF + .40*PBE exchange, PBE correlation)
#    RKS for closed shells (spin = 0), UKS otherwise.
# ---------------------------------------------------------------------
if mol.spin == 0:
    mf = dft.RKS(mol)
else:
    mf = dft.UKS(mol)

# RI-JK for the SCF by default (much faster for large basis sets);
# --exact_scf switches to conventional four-index J/K
if not args.exact_scf:
    mf = mf.density_fit()
    if args.scf_df_outcore:
        mf.with_df.max_memory = 200  # forces disk-backed storage

mf.xc = '.60*HF + .40*PBE, PBE'
if args.grid == 'tbm':
    # Turbomole-style fixed grid (turbomole_grid.py, copied into the run
    # directory by generate_ecp_ri.py); also sets small_rho_cutoff = 0, so
    # the output grid is exactly the TBM quadrature (incl. zero-weight
    # padding points, as before)
    from turbomole_grid import use_tbm_grid
    mf = use_tbm_grid(mf, level=GRID_LEVEL)
else:
    mf.grids.level = GRID_LEVEL

# canonical orthogonalization if the AO overlap is near-singular (only
# active then; relevant for the diffuse def2-QZVPPD basis on clusters,
# e.g. WATER27). The MO coefficients then have nmo < nao columns, which
# coulomb_local.py handles (it only slices columns).
from pyscf import scf as _scf
mf = _scf.addons.remove_linear_dep_(mf)

log("starting SCF")
with Timer() as t_scf:
    mf.kernel()
stages.append(("SCF (PBE0)", t_scf))

# The RI-JK integrals of the SCF are not used any more (everything below
# only needs mo_coeff/mo_occ/mo_energy and mf.scf_summary). Free them
# before the Y build; for C60/def2-QZVP this is about 210 GB.
if getattr(mf, 'with_df', None) is not None:
    mf.with_df.reset()

# SCF summary for the .out file
print(f"System                = {MOL_LABEL}")
print(f"SCF J/K method        = {'exact' if args.exact_scf else 'density-fitted (RI-JK)'}")
if not args.exact_scf:
    print(f"SCF DF storage        = {'disk (outcore, forced)' if args.scf_df_outcore else 'memory (default)'}")
print(f"Reference             = {'RKS' if mol.spin == 0 else 'UKS'}")
print(f"Basis                 = {mol.basis}")
print(f"Integration grid      = {GRID_TAG}")
print(f"nmo / nao             = {np.asarray(mf.mo_coeff).shape[-1]} / {mol.nao_nr()}")
print(f"SCF converged         = {mf.converged}")
print(f"SCF energy            = {mf.e_tot:.12f}")
print(f"SCF time              = {t_scf.dt:.3f} s")
print(f"SCF peak RSS so far   = {t_scf.peak_after:.1f} MB")

# an unconverged SCF does not stop the run; the flag is written to the
# energies file (last column) so that checks_ri.py can catch it
if not mf.converged:
    print(f"WARNING: SCF did not converge for {MOL_LABEL}; downstream "
          f"MP2/EXX densities are computed anyway but should not be "
          f"trusted without checking this run.")

# grid of the SCF = output grid for all densities (bohr, bohr^3)
coords, weights = mf.grids.coords, mf.grids.weights
nocc_report = int(np.count_nonzero(mf.mo_occ if mf.mo_occ.ndim == 1 else mf.mo_occ[0]))
print(f"ngrid = {coords.shape[0]}   nao = {mol.nao_nr()}")

# ---------------------------------------------------------------------
# 3. Build Y (the only large object needed on the grid) and the
#    DF-MP2 energies. A memory estimate is printed first, so the .out
#    file shows the expectation even if the job is killed later.
#
#    Y_P^ia = sum_jb F_iajb d_P^jb  (see coulomb_local.py, section E)
# ---------------------------------------------------------------------
from pyscf import df as _df
_aux_for_est = EFFECTIVE_AUXBASIS or _df.addons.make_auxbasis(mol, mp2fit=True)
_naux_est = _df.addons.make_auxmol(mol, _aux_for_est).nao_nr()
for k, v in coulomb_memory_estimate(mf, _naux_est, split=SPLIT).items():
    print(f"  memory estimate: {k:45s} {v:10.1f} MB")
print(f"  memory estimate: {'AO three-index block (1.5*p_block*nao^2)':45s} "
      f"{1.5 * P_BLOCK * mol.nao_nr()**2 * 8 / 1024**2:10.1f} MB")

log("building Y")
with Timer() as t_Y:
    Y_profile = {}
    # localize=True only when screening is requested; localization alone
    # does not change the density
    Yd = build_coulomb_Y(mf, auxbasis=EFFECTIVE_AUXBASIS, p_block=P_BLOCK,
                         split=SPLIT, localize=SCREEN_TOL > 0,
                         work_mb=args.work_mb, profile=Y_profile, verbose=True)
stages.append(("Y build (RI Coulomb)", t_Y))

# DF-MP2 energies from the same integrals (reference for the grid check)
E_DF = Yd["E_tot"]
E_OS = Yd["E_os"]
E_SS = Yd["E_ss"]
print(f"Auxiliary basis        = {EFFECTIVE_AUXBASIS or '(default: MP2-fit basis)'}")
if AUXBASIS_FALLBACK_REASON is not None:
    print(f"Auxiliary basis requested = {args.auxbasis}  "
          f"(dropped: {AUXBASIS_FALLBACK_REASON})")
print(f"Reference type         = {Yd['reference']}")
print(f"E(DF-MP2), OS          = {E_OS:.12f}")
print(f"E(DF-MP2), SS          = {E_SS:.12f}")
print(f"E(DF-MP2), total       = {E_DF:.12f}")
print(f"Y build time           = {t_Y.dt:.3f} s")
print(f"Y build peak RSS so far = {t_Y.peak_after:.1f} MB")
print(f"  naux                    = {Y_profile.get('naux')}")
print(f"  metric factorisation    = {Y_profile.get('metric')}  (nK = {Y_profile.get('nK')})")
print(f"  pair block (j_block)    = {Y_profile.get('j_block')}")
print(f"  int3c + fit time        = {Y_profile.get('int3c_time', 0):.3f} s")
print(f"  amplitude/Y time        = {Y_profile.get('y_build_time', 0):.3f} s")
print(f"  backtransform/localize  = {Y_profile.get('backtransform_localize_time', 0):.3f} s"
      f"  (localized = {Yd['localized']})")
print(f"  Y tensors kept          = {Y_profile.get('Y_mb', 0):.1f} MB")

# ---------------------------------------------------------------------
# 4. Coulomb hole gauge MP2 energy density on the grid
#    q(r) = sum_ia phi_i(r) phi_a(r) sum_P U_P(r) Y_P^ia
# ---------------------------------------------------------------------
log("evaluating Coulomb hole gauge on the grid")
with Timer() as t_grid:
    grid_profile = {}
    q_os, q_ss = eval_coulomb_density_batched(
        mol, Yd, coords, weights=weights, batch_size=BATCH,
        target_mb=args.target_mb, screen_tol=SCREEN_TOL,
        profile=grid_profile, verbose=True)
stages.append(("grid (Coulomb MP2)", t_grid))

# total density for the 11-column grid file; with --no_split, q_ss
# already holds the total and q_os is None
q_mp2 = q_ss if q_os is None else q_os + q_ss
del Yd  # Y tensors are not needed any more

# Grid check: the integrated density must reproduce E(DF-MP2) up to the
# quadrature error (and the screening error if screen_tol > 0)
E_mp2_grid = float(np.dot(weights, q_mp2))
E_mp2_total = E_mp2_grid  # alias, same meaning as in densities_ri.py
grid_minus_E = E_mp2_grid - E_DF
print(f"Grid integral q_mp2   = {E_mp2_grid:.12f}")
print(f"Grid - E(DF-MP2)      = {grid_minus_E:.3e}")
if q_os is not None:
    print(f"Grid integral q_os    = {float(np.dot(weights, q_os)):.12f}")
    print(f"Grid integral q_ss    = {float(np.dot(weights, q_ss)):.12f}")
print(f"grid time               = {t_grid.dt:.3f} s")
print(f"grid peak RSS so far    = {t_grid.peak_after:.1f} MB")
print(f"  grid batch (effective)  = {grid_profile.get('batch')}")
print(f"  potential time          = {grid_profile.get('potential_time', 0):.3f} s")
print(f"  AO time                 = {grid_profile.get('ao_time', 0):.3f} s")
print(f"  GEMM time               = {grid_profile.get('gemm_time', 0):.3f} s")
if SCREEN_TOL > 0:
    kept_frac = grid_profile['occ_kept'] / max(1, grid_profile['occ_possible'])
    print(f"  screening tol           = {SCREEN_TOL:.1e}")
    print(f"  occupied blocks kept    = {kept_frac:.4f}")
    print(f"  screening L1 bound      = {grid_profile['screen_l1_bound']:.3e} Eh")

# ---------------------------------------------------------------------
# 5. Density features (rho, gradient invariants, tau) on the same grid
#    rho_s, gss' = grad rho_s . grad rho_s', tau_s = 0.5 sum_i |grad phi_is|^2
# ---------------------------------------------------------------------
log("evaluating density features")
with Timer() as t_feat:
    feat = eval_features_batched(mol, mf, coords, batch_size=BATCH)
stages.append(("features (rho, grad, tau)", t_feat))

rho = feat["rho"]
rho_a, rho_b = feat["rho_a"], feat["rho_b"]
gaa, gab, gbb = feat["gaa"], feat["gab"], feat["gbb"]
tau_a, tau_b = feat["tau_a"], feat["tau_b"]
# sanity check: the integrated density must give the number of electrons
print(f"Grid integral rho     = {float(np.dot(weights, rho)):.8f}  "
      f"(nelectron = {mol.nelectron})")

# MP2 correlation energy per electron, e = q / rho; set to zero where the
# density is negligible to avoid division by (almost) zero
e_mp2 = np.zeros_like(q_mp2)
mask = rho > 1e-12
e_mp2[mask] = q_mp2[mask] / rho[mask]

# ---------------------------------------------------------------------
# 6. Exact-exchange energy density on the same PBE60 orbitals
#    (returns exx_b = exx_a for a restricted reference)
#    E_x(HF) = 0.5 * int (exx_a + exx_b) dr
# ---------------------------------------------------------------------
log("evaluating EXX density")
with Timer() as t_exx:
    exx_profile = {}
    exx_a, exx_b = exx_density_batched(mol, mf, coords, batch_size=BATCH,
                                       target_mb=args.target_mb,
                                       profile=exx_profile)
    E_x_HF = 0.5 * float(np.dot(exx_a + exx_b, weights))
stages.append(("EXX density", t_exx))

print(f"Integrated E_x(HF)    = {E_x_HF:.12f}")
print(f"EXX time                = {t_exx.dt:.3f} s")
print(f"EXX peak RSS so far     = {t_exx.peak_after:.1f} MB")
print(f"  n_batches               = {exx_profile.get('n_batches')}")
print(f"  rpq size per batch      = {exx_profile.get('rpq_mb', 0):.1f} MB")
print(f"  int1e_grids total time  = {exx_profile.get('int1e_grids_time', 0):.3f} s")
print(f"  contraction total time  = {exx_profile.get('contraction_time', 0):.3f} s")

# ---------------------------------------------------------------------
# 7. Output files (same layout as densities_coulomb_ri.py)
#
#   grid.txt: rho_a rho_b gaa gab gbb tau_a tau_b exx_a exx_b q_mp2
#             e_mp2_per_electron
#   q_mp2 is the TOTAL Coulomb hole gauge density (OS + SS).
#   All values in atomic units, one line per grid point, in the same
#   order as the weights file.
# ---------------------------------------------------------------------
log("writing output files")
with open(f'{OUT_PREFIX}_grid.txt', 'w') as f:
    f.write('# rho_a  rho_b  gaa  gab  gbb  tau_a  tau_b  '
            'exx_a  exx_b  q_mp2  e_mp2_per_electron\n')
    for ra, rb, ga, gb, gc, ta, tb, xa, xb, q, e in zip(
            rho_a, rho_b, gaa, gab, gbb, tau_a, tau_b,
            exx_a, exx_b, q_mp2, e_mp2):
        f.write(
            f"{ra:12.6e} {rb:12.6e} {ga:12.6e} {gb:12.6e} {gc:12.6e} "
            f"{ta:12.6e} {tb:12.6e} {xa:12.6e} {xb:12.6e} "
            f"{q:12.6e} {e:12.6e}\n"
        )
print(f"Written {OUT_PREFIX}_grid.txt")

with open(f'{OUT_PREFIX}_weights.txt', 'w') as f:
    for w in weights:
        f.write(f"{w:12.6e}\n")
print(f"Written {OUT_PREFIX}_weights.txt")

# opposite spin / same spin parts, separate file so the 11-column grid
# file keeps its layout (named _os_ss.txt, not _grid.txt, so that
# checks_ri.py's *_grid.txt glob does not pick it up)
if q_os is not None:
    with open(f'{OUT_PREFIX}_os_ss.txt', 'w') as f:
        f.write('# q_os  q_ss   (q_os + q_ss = q_mp2 in the grid file)\n')
        for a, b in zip(q_os, q_ss):
            f.write(f"{a:12.6e} {b:12.6e}\n")
    print(f"Written {OUT_PREFIX}_os_ss.txt")

# energies.txt: 9 columns; column 2 is E(DF-MP2), column 6 is
# Grid - E(DF-MP2); SCF_converged stays last for checks_ri.py
#   E_xc_SCF : XC energy of the SCF functional (incl. the 0.60 HF part)
#   E_bare   : E_tot - E_xc_SCF, all energy terms except XC, used to
#              rebuild total energies with a new functional
E_xc_SCF = mf.scf_summary['exc']
E_bare = mf.e_tot - E_xc_SCF
with open(f'{OUT_PREFIX}_energies.txt', 'w') as f:
    f.write('# code=coulomb_ri\n')
    f.write('#  E_tot                E_DF_MP2             Grid_MP2             '
            'E_mp2_total          E_x_HF               Grid_minus_EDF       '
            'E_xc_SCF             E_bare               SCF_converged\n')
    f.write(f'{mf.e_tot:20.12f}  {E_DF:20.12f}  {E_mp2_grid:20.12f}  '
            f'{E_mp2_total:20.12f}  {E_x_HF:20.12f}  {grid_minus_E:20.3e}  '
            f'{E_xc_SCF:20.12f}  {E_bare:20.12f}  {mf.converged}\n')
print(f"Written {OUT_PREFIX}_energies.txt")

# ---------------------------------------------------------------------
# 8. Timing / memory profile
#    One header line with the run settings, a table with time and RSS
#    per stage, then the sub-stage details of the Y build, the grid
#    stage and the EXX stage.
# ---------------------------------------------------------------------
total_time = sum(t.dt for _, t in stages)

with open(PROFILE_OUT, 'w') as f:
    f.write(f"# code=coulomb_ri  system={MOL_LABEL}  nao={mol.nao_nr()}  "
            f"nocc(alpha or restricted)={nocc_report}  ngrid={coords.shape[0]}  "
            f"j_block={Y_profile.get('j_block')}  "
            f"p_block={P_BLOCK}  work_mb={args.work_mb}  split={SPLIT}  "
            f"screen_tol={SCREEN_TOL}  grid={GRID_TAG}  basis={mol.basis}  "
            f"auxbasis={EFFECTIVE_AUXBASIS or 'default(mp2fit)'}  naux={Y_profile.get('naux')}  "
            f"scf_converged={mf.converged}\n")
    if AUXBASIS_FALLBACK_REASON is not None:
        f.write(f"# auxbasis_requested={args.auxbasis}  "
                f"auxbasis_fallback_reason={AUXBASIS_FALLBACK_REASON}\n")
    f.write(f"{'stage':30s} {'time (s)':>10s} {'RSS before (MB)':>16s} "
            f"{'RSS after (MB)':>15s} {'peak so far (MB)':>17s}\n")
    for name, t in stages:
        f.write(f"{name:30s} {t.dt:10.3f} {t.rss_before:16.1f} "
                f"{t.rss_after:15.1f} {t.peak_after:17.1f}\n")
    f.write(f"{'TOTAL':30s} {total_time:10.3f}\n")

    f.write("\n# Y build sub-stages\n")
    f.write(f"naux                    = {Y_profile.get('naux')}\n")
    f.write(f"metric                  = {Y_profile.get('metric')}  nK = {Y_profile.get('nK')}\n")
    f.write(f"int3c + fit time        = {Y_profile.get('int3c_time', 0):.3f} s\n")
    f.write(f"amplitude/Y time        = {Y_profile.get('y_build_time', 0):.3f} s\n")
    f.write(f"backtransform/localize  = {Y_profile.get('backtransform_localize_time', 0):.3f} s\n")
    f.write(f"Y tensors kept          = {Y_profile.get('Y_mb', 0):.1f} MB\n")
    f.write(f"E_os = {E_OS:.12f}  E_ss = {E_SS:.12f}  E_DF = {E_DF:.12f}\n")

    f.write("\n# grid sub-stages\n")
    f.write(f"grid batch (effective)  = {grid_profile.get('batch')}\n")
    f.write(f"potential time          = {grid_profile.get('potential_time', 0):.3f} s\n")
    f.write(f"AO time                 = {grid_profile.get('ao_time', 0):.3f} s\n")
    f.write(f"GEMM time               = {grid_profile.get('gemm_time', 0):.3f} s\n")
    if SCREEN_TOL > 0:
        f.write(f"screening tol           = {SCREEN_TOL:.1e}\n")
        f.write(f"occupied blocks kept    = {grid_profile['occ_kept']} / {grid_profile['occ_possible']}\n")
        f.write(f"screening L1 bound      = {grid_profile['screen_l1_bound']:.3e} Eh\n")

    f.write("\n# EXX density sub-stages\n")
    f.write(f"n_batches               = {exx_profile.get('n_batches')}\n")
    f.write(f"rpq size per batch      = {exx_profile.get('rpq_mb', 0):.1f} MB\n")
    f.write(f"int1e_grids total time  = {exx_profile.get('int1e_grids_time', 0):.3f} s\n")
    f.write(f"contraction total time  = {exx_profile.get('contraction_time', 0):.3f} s\n")

    f.write(f"\nSCF converged           = {mf.converged}\n")

print(f"Written {PROFILE_OUT}")
print()
print(f"{'stage':30s} {'time (s)':>10s} {'RSS before (MB)':>16s} "
      f"{'RSS after (MB)':>15s} {'peak so far (MB)':>17s}")
for name, t in stages:
    print(f"{name:30s} {t.dt:10.3f} {t.rss_before:16.1f} "
          f"{t.rss_after:15.1f} {t.peak_after:17.1f}")
print(f"{'TOTAL':30s} {total_time:10.3f}")

# ---------------------------------------------------------------------
# 9. One-line SUMMARY records (key=value), easy to grep from many
#    SLURM .out files. Same keys as densities_coulomb_ri.py plus
#    screen_tol.
# ---------------------------------------------------------------------
peak_overall = peak_rss_mb()
print()
print(f"SUMMARY code=coulomb_ri system={MOL_LABEL} nao={mol.nao_nr()} "
      f"ngrid={coords.shape[0]} total_time_s={total_time:.3f} "
      f"peak_rss_mb={peak_overall:.1f} "
      f"auxbasis={EFFECTIVE_AUXBASIS or 'default'} "
      f"auxbasis_requested={args.auxbasis or 'default'} "
      f"auxbasis_fallback={AUXBASIS_FALLBACK_REASON is not None} "
      f"naux={Y_profile.get('naux')} split={SPLIT} screen_tol={SCREEN_TOL} "
      f"scf_converged={mf.converged}")

print(f"SUMMARY_ENERGY code=coulomb_ri system={MOL_LABEL} "
      f"E_tot={mf.e_tot:.12f} E_mp2_total={E_mp2_total:.12f} "
      f"E_x_HF={E_x_HF:.12f} E_DF_MP2={E_DF:.12f} "
      f"E_os={E_OS:.12f} E_ss={E_SS:.12f} "
      f"Grid_minus_EDF={grid_minus_E:.6e} "
      f"E_xc_SCF={E_xc_SCF:.12f} E_bare={E_bare:.12f} "
      f"scf_converged={mf.converged}")
