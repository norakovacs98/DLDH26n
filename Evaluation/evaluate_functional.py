#!/usr/bin/env python3
"""
evaluate_functional.py   (formerly densities_eval_ri.py)

=====================================================================
 Post-SCF evaluation of a trained NN-LMF doubly local double hybrid
 on ONE molecule, from precomputed grid data
=====================================================================

Overview
--------
Reads the grid files written by the orbital generation stage
(coulomb_densities.py / coulomb_local.py, or the older densities_ri.py /
ri_local.py) and evaluates the trained functional on them. EXX and MP2
are NOT recomputed: the exact exchange and MP2 correlation energy
densities are read from disk. Only the neural network forward pass,
the semilocal PBE exchange and B97 correlation, and the grid integrals
are computed here.

The functional (per volume, integrated with the grid weights):

    e_xc(r) = (1 - f_x(r))   e_x^PBE(r) + f_x(r)   e_x^HF(r)
            + (1 - f_MP2(r)) e_c^B97(r) + f_MP2(r) e_c^MP2(r)

    E_tot(NN) = E_bare + int e_xc(r) dr,   E_bare = E_tot(SCF) - E_xc(SCF)

f_x and f_MP2 are the two local mixing functions (LMFs) predicted by
the neural network (nn_lmf.py) from the semilocal density features.

Inputs (in --src_dir, exactly one set per directory)
----------------------------------------------------
    *_grid.txt      11 columns: rho_a rho_b gaa gab gbb tau_a tau_b
                    exx_a exx_b q_mp2 e_mp2_per_electron
    *_weights.txt   grid weights, same row order
    *_energies.txt  9 columns, the 8th (E_bare) and 9th (SCF_converged)
                    are used here
Plus, in the current directory: nn_lmf.py, dft.py, and the trained
weight files <weights_base>_exx_<suffix> and <weights_base>_mp2_<suffix>.

Output (in --out_dir)
---------------------
    energies_nn.csv  columns E_xc_NN, E_tot_NN, E_MP2_int; a row is
                     APPENDED on every run (header written only once)
    stdout           the line "E_tot(NN) : ..." (parsed by checks.py)

The CSV schema is the same as in the older Turbomole-based densities.py
evaluation, so calculate_mae.py, wtmad.py and checks.py read this
script's output unchanged.

Meant to run as one SLURM job per molecule (job directories prepared
by eva_generate.py). No geometry, charge or spin is needed, so the
script needs no per-molecule patching; the paths are command line
arguments.

Usage:
    python3 evaluate_functional.py \
        --src_dir  /path/to/orbitals/density_jobs/BH76/nh3 \
        --out_dir  /path/to/evaluation/density_jobs/BH76/nh3 \
        --weights_base ./weights_epoch \
        --weights_suffix 800
"""
import argparse
import csv
import pathlib

import numpy as np
import tensorflow as tf

from nn_lmf import build as build_net, load_turbomole
import dft as b97  # PBE exchange + B97 correlation, per-volume


# ----------------------------------------------------------------------
# 1. Command line arguments
# ----------------------------------------------------------------------
p = argparse.ArgumentParser(
    description="Evaluate a trained NN_LMF model on one molecule's precomputed RI/DF grid data")
p.add_argument("--src_dir", required=True,
               help="molecule directory with the *_grid.txt/*_weights.txt/*_energies.txt triple")
p.add_argument("--out_dir", required=True,
               help="directory to write energies_nn.csv into (created if missing)")
p.add_argument("--weights_base", required=True,
               help="path prefix for the trained weights, e.g. /path/to/weights_epoch")
p.add_argument("--weights_suffix", default="100",
               help="epoch suffix of the trained weights (default: 100)")
p.add_argument("--batch", type=int, default=500, help="batch size for NN predict")
args = p.parse_args()

src_dir = pathlib.Path(args.src_dir)
out_dir = pathlib.Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------
# 2. Locate and read the RI/DF grid, weights, and energies files
#
# Column layout written by the orbital generation stage:
#   grid.txt:     rho_a rho_b gaa gab gbb tau_a tau_b exx_a exx_b
#                 q_mp2 e_mp2_per_electron
#   weights.txt:  one quadrature weight per line, same row order
#   energies.txt: 9 columns. MO gauge pipeline (densities_ri.py):
#                   E_tot Tr_A_MP2 Grid_MP2 E_mp2_total E_x_HF
#                   Grid_minus_Tr E_xc_SCF E_bare SCF_converged
#                 Coulomb gauge pipeline (coulomb_densities.py): same
#                 positions, with E_DF_MP2 in column 2 and
#                 Grid_minus_EDF in column 6.
#   The parser below uses the MO gauge names for all columns; this is
#   harmless, because only E_bare and SCF_converged are used, and both
#   layouts have them at the same positions.
#
# This duplicates a small part of auxiliary_functions._read_molecule
# from the training codebase, rather than importing it, so this script
# can run standalone in a per-molecule SLURM job directory without a
# dependency on the training code's other imports.
# ----------------------------------------------------------------------
def find_triple(base: pathlib.Path):
    """Return the paths (grid, weights, energies) of the one data set in base.

    The common file stem is taken from the single *_grid.txt file; more
    than one *_grid.txt is an error, so that a directory with several
    runs (e.g. different auxiliary bases) is never evaluated by accident.
    """
    grid_files = sorted(base.glob("*_grid.txt"))
    if not grid_files:
        raise FileNotFoundError(f"no *_grid.txt found in {base}")
    if len(grid_files) > 1:
        raise FileNotFoundError(
            f"expected exactly one *_grid.txt in {base}, found "
            f"{len(grid_files)}: {[f.name for f in grid_files]}")
    grid_file = grid_files[0]
    stem = grid_file.name[: -len("_grid.txt")]
    weights_file = base / f"{stem}_weights.txt"
    energies_file = base / f"{stem}_energies.txt"
    return grid_file, weights_file, energies_file


def parse_energies_file(path: pathlib.Path) -> dict:
    """Parse the single data line of *_energies.txt into a dict.

    Comment lines (#) are skipped. The first 8 fields are floats, the
    last one is the SCF convergence flag ('True' / 'False').
    """
    lines = [ln.strip() for ln in path.read_text().splitlines()
              if ln.strip() and not ln.strip().startswith('#')]
    if len(lines) != 1:
        raise ValueError(f"{path}: expected exactly one data line, found {len(lines)}")
    tokens = lines[0].split()
    if len(tokens) != 9:
        raise ValueError(
            f"{path}: expected 9 fields (8 numeric + SCF_converged), "
            f"found {len(tokens)}: {tokens}")
    keys = ['E_tot', 'Tr_A_MP2', 'Grid_MP2', 'E_mp2_total', 'E_x_HF',
             'Grid_minus_Tr', 'E_xc_SCF', 'E_bare']
    values = dict(zip(keys, (float(t) for t in tokens[:-1])))
    values['SCF_converged'] = (tokens[-1] == 'True')
    return values


grid_file, weights_file, energies_file = find_triple(src_dir)

# all grid quantities in atomic units, one row per grid point
grid = np.loadtxt(grid_file, comments='#', dtype=np.float64)
(rho_a, rho_b, gaa, gab, gbb, tau_a, tau_b,
 exx_a, exx_b, q_mp2, _e_mp2_per_electron) = grid.T

weights = np.loadtxt(weights_file, comments='#', dtype=np.float64)

energies = parse_energies_file(energies_file)
if not energies['SCF_converged']:
    print(f"WARNING: {src_dir} has SCF_converged=False; "
          f"evaluating on an unconverged reference.")
# all energy terms of the PBE60 SCF except XC (kinetic, nuclear
# attraction, Coulomb, nuclear repulsion); the new XC energy is added
E_rest = energies['E_bare']   # E_tot(PBE60 SCF) - Exc(PBE60 SCF)


# ----------------------------------------------------------------------
# 3. Neural network forward pass (two passes, spin-symmetrized)
#
# Input order verified against data_loading.make_feature_matrices and
# dft.py: [rho_a, rho_b, gaa, gab, gbb, tau_a, tau_b]. This is NOT the
# same order the older Turbomole-based densities.py used
# ([rho_a, rho_b, gaa, gbb, gab, tau_a, tau_b], gbb and gab swapped).
#
# The network is evaluated once with the original and once with the
# alpha/beta swapped features; the average makes the LMFs exactly
# invariant under spin exchange (for closed shells both passes agree).
# Features are compressed with a signed logarithm, sign(x) ln(1 + |x|),
# as in training.
# ----------------------------------------------------------------------
net = build_net()
load_turbomole(net, base=args.weights_base, suffix=args.weights_suffix)

def signed_log(x):
    """sign(x) * ln(1 + |x|), the input transformation used in training."""
    return np.sign(x) * np.log1p(np.abs(x))

feats1 = np.vstack([rho_a, rho_b, gaa, gab, gbb, tau_a, tau_b]).T
feats2 = np.vstack([rho_b, rho_a, gbb, gab, gaa, tau_b, tau_a]).T  # alpha/beta mirrored
xin1 = signed_log(feats1).astype("float32")
xin2 = signed_log(feats2).astype("float32")

pred1 = net.predict(xin1, batch_size=args.batch, verbose=0)  # -> [f_x, f_mp2]
pred2 = net.predict(xin2, batch_size=args.batch, verbose=0)
f_x   = 0.5 * (pred1[:, 0] + pred2[:, 0])
f_mp2 = 0.5 * (pred1[:, 1] + pred2[:, 1])

# clamp tiny numerical drift (the sigmoid output is already in [0, 1])
f_x   = np.clip(f_x,   0.0, 1.0)
f_mp2 = np.clip(f_mp2, 0.0, 1.0)


# ----------------------------------------------------------------------
# 4. Per-volume exchange-correlation pieces
#
# Formulas identical to the old densities.py; dft.py itself is
# unchanged. This is the algebraic reduction of dft.py's
# make_exc_density_calc for the trained model's configuration
# (RS_MODEL=False, QAC_MODEL=['none'], i.e. qac = 0.5, so the
# 2 * qac prefactor is 1), verified against dft.py directly rather than
# assumed.
# ----------------------------------------------------------------------

# semilocal PBE exchange energy density, per spin (dft.py works in float32)
ex_pbe_a = b97._xpbe(tf.constant(rho_a, dtype=tf.float32),
                     tf.constant(gaa,   dtype=tf.float32)).numpy()
ex_pbe_b = b97._xpbe(tf.constant(rho_b, dtype=tf.float32),
                     tf.constant(gbb,   dtype=tf.float32)).numpy()
e_x_pbe_vol = ex_pbe_a + ex_pbe_b

# exact exchange density from disk; the orbital generation writes exx_a,
# exx_b as true per-spin exact-exchange densities (restricted
# reference: exx_a == exx_b by spin symmetry), so this uses the same
# 0.5*(exx_a+exx_b) formula the orbital generation uses for E_x_HF
e_x_hf_vol = 0.5 * (exx_a + exx_b)

# B97 correlation coefficients: these four constants must match
# calc.py's SCAL_OPP, SCAL_SS, C_SS, C_OPP exactly, since they are the
# fixed (non-trainable in this configuration) B97 correlation
# coefficients the model was trained with. If calc.py's values change,
# this file needs updating too.
#   SCAL_OPP  6 opposite spin expansion coefficients c_opp,0..5
#   SCAL_SS   7 same spin coefficients c_ss,0..5 plus the mixed term
#   C_SS, C_OPP  gamma parameters of the B97 gradient variable
# Coefficient set of an earlier fit, kept for reference:
#1.1600925922e+00 -2.1188292503e+00 3.6303226948e+00 -1.9056546688e+00 0.0000000000e+00 0.0000000000e+00 2.7720600367e-01 -4.9599540234e-01 9.1651558876e-0
#1 -6.5471917391e-01 0.0000000000e+00 0.0000000000e+00 0.0000000000e+00 4.9870000221e-03 9.5440000296e-02

SCAL_OPP = tf.constant([1.511628917 , -4.2166950473,  8.2728198025, -6.0265241946,  0.          ,  0.            ], dtype=tf.float32)
SCAL_SS  = tf.constant([-0.0667293976,  0.7420005172, -0.8474474742,  0.1797997541,  0.          ,  0.          ,  0.          ], dtype=tf.float32)

C_SS     = tf.constant([0.09544],  dtype=tf.float32)
C_OPP    = tf.constant([0.004987], dtype=tf.float32)

# semilocal B97 correlation energy density (OS + SS)
e_c_b97_vol = b97._b97(
    SCAL_OPP, SCAL_SS, C_SS, C_OPP,
    tf.constant(rho_a, dtype=tf.float32),
    tf.constant(gaa,   dtype=tf.float32),
    tf.constant(rho_b, dtype=tf.float32),
    tf.constant(gbb,   dtype=tf.float32),
    tf.constant(tau_a, dtype=tf.float32),
    tf.constant(tau_b, dtype=tf.float32)
).numpy()

# MP2 correlation from disk: only a total q_mp2 is used here, not the
# separate opposite spin / same spin split. dft.py's
# make_exc_density_calc only ever uses mp2_opp + mp2_par as a sum, and
# that sum is exactly what q_mp2 already is, so q_mp2 is used directly.
e_c_mp2_vol = q_mp2

# Local mixing (per-volume)
e_x_loc_vol  = (1.0 - f_x)   * e_x_pbe_vol  + f_x   * e_x_hf_vol
e_c_loc_vol  = (1.0 - f_mp2) * e_c_b97_vol  + f_mp2 * e_c_mp2_vol
e_xc_loc_vol = e_x_loc_vol + e_c_loc_vol

# Integrate with the grid weights
E_x_pbe   = float(np.dot(e_x_pbe_vol,  weights))
E_x_hf    = float(np.dot(e_x_hf_vol,   weights))
E_c_b97   = float(np.dot(e_c_b97_vol,  weights))
E_c_mp2   = float(np.dot(e_c_mp2_vol,  weights))
E_xc_loc  = float(np.dot(e_xc_loc_vol, weights))
E_tot_NN  = E_rest + E_xc_loc
E_mp2_int = E_c_mp2  # raw MP2 integral, stored in the CSV for reference


# ----------------------------------------------------------------------
# 5. Output
#
# The "E_tot(NN)" print is kept literal, since checks.py's regex
# r"E_tot\(NN\)" scans the SLURM log for exactly this string.
# energies_nn.csv is opened in append mode: running the job twice in
# the same directory gives two rows.
# ----------------------------------------------------------------------
print("┌── NN+B97 local-hybrid results (RI/DF) ──────────")
print(f"  E_xc(NN-LH) : {E_xc_loc:20.12f}")
print(f"  E_tot(NN)   : {E_tot_NN:20.12f}")
print("└──────────────────────────────────────────────────")

out = out_dir / "energies_nn.csv"
if not out.exists():
    out.write_text("E_xc_NN,E_tot_NN,E_MP2_int\n")
with out.open("a", newline="") as f:
    csv.writer(f).writerow([E_xc_loc, E_tot_NN, E_mp2_int])
