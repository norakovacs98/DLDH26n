# auxiliary_functions.py
#
# Low level helpers of the training code:
#   _read_molecule        reads the precomputed grid files of one molecule
#   _parse_energies_file  reads *_energies.txt (E_bare, SCF convergence)
#   _pad_to_15            pads the 11 row feature layout to 15 rows
#   build_feature_matrices  alpha-beta / beta-alpha stacking of features
#   extract_mols          molecule names of a stoichiometry expression

import os
import pathlib
import numpy as np
import csv
from debugtest import debugtest
#from BH76 import BH76
#from W417 import W417
import tensorflow as tf

def _pad_to_15(feat: np.ndarray) -> np.ndarray:
    """
    If `feat` has the short 11-row layout
      ρa ρb gaa gbb gab τa τb exx_a exx_b mp2_opp mp2_par
    append four zero rows (la, lb, easr, ebsr) **after τb** so that
    the final order is the canonical 15-row layout used by the old code.
    """
    if feat.shape[0] == 11:
        zeros = np.zeros((4, feat.shape[1]), dtype=feat.dtype)
        # rows 0-6 are up to τb, rows 7-10 will be zeros,
        # the last 4 rows keep the EXX + MP2 data.
        feat = np.vstack((feat[:7], zeros, feat[7:]))
    return feat

def _unstack_array(a: np.ndarray, axis: int) -> np.ndarray:
    return np.moveaxis(a, axis, 0)


def _parse_energies_file(path: pathlib.Path) -> dict:
    """
    Parses the plain-text energies.txt written by the orbital generation
    (coulomb_densities.py; older runs: densities_ri.py). Only E_bare and
    SCF_converged are used; their positions (8th and 9th column) are the
    same in both layouts, while the names of columns 2 and 6 below are
    those of densities_ri.py (E_DF_MP2 and Grid_minus_EDF in
    coulomb_densities.py).

    The file has one or more comment lines starting with '#', followed
    by exactly one data line. The data line's last token is
    SCF_converged ("True"/"False"), which is not a float, so it is
    separated from the leading numeric tokens by a plain split rather
    than passed through np.loadtxt (which would fail on a mixed
    numeric/string row).

    Returns a dict keyed by the column names written in
    densities_ri.py's header line, in the same order:
        E_tot, Tr_A_MP2, Grid_MP2, E_mp2_total, E_x_HF,
        Grid_minus_Tr, E_xc_SCF, E_bare
    plus 'SCF_converged' as a Python bool.
    """
    lines = [ln.strip() for ln in path.read_text().splitlines()
              if ln.strip() and not ln.strip().startswith('#')]
    if len(lines) != 1:
        raise ValueError(
            f"{path}: expected exactly one data line, found {len(lines)}")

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


def _read_molecule(path: str, molecule: str):
    """
    Reads the RI/DF grid data of one molecule, produced by
    coulomb_densities.py / coulomb_local.py (Coulomb hole gauge MP2
    correlation energy density on PBE60 orbitals; the older MO trace
    gauge files of densities_ri.py / ri_local.py have the same layout).
    Replaces the earlier .npy based reader; the files here are plain
    text, and one molecule directory holds one grid.txt / weights.txt /
    energies.txt triple, named with a shared prefix that depends on
    the run's --method and --auxbasis flags (see OUT_PREFIX in
    densities_ri.py), so the triple is located by glob rather than a
    hardcoded filename.

    e_1e (the value returned in the first slot, kept under that name
    so read_grid_points_for_molecule and Trainer._reaction_forward
    need no change) is E_bare = E_tot(PBE0 SCF) - Exc(PBE0 SCF), the
    SCF's own exchange correlation energy stripped out. This is the
    quantity the network's grid integrated e_xc(r) is added onto,
    since that network output is built to replace the whole exchange
    correlation term (exact exchange admixture, DFA correlation, and
    MP2 correlation, all locally mixed) rather than to correct it.

    Only a single, total q_mp2 is available in this pipeline, not a
    separate opposite spin / same spin split. dft.py's
    make_exc_density_calc only ever consumes mp2_opp + mp2_par as a
    sum (never separately), so q_mp2 is placed directly in the
    mp2_opp slot and mp2_par is filled with zeros; their sum, the
    only thing dft.py actually uses, is then exactly q_mp2. This is
    why DFTLayer.py, dft.py, model_creator.py, and
    data_loading.py's make_feature_matrices need no changes at all.
    """
    base = pathlib.Path(path) / molecule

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

    # ---------- grid quantities ----------
    # columns written by densities_ri.py:
    # rho_a rho_b gaa gab gbb tau_a tau_b exx_a exx_b q_mp2 e_mp2_per_electron
    grid = np.loadtxt(grid_file, comments='#', dtype=np.float32)
    (rho_a, rho_b, gaa, gab, gbb, tau_a, tau_b,
     exx_a, exx_b, q_mp2, _e_mp2_per_electron) = grid.T

    mp2_opp = q_mp2
    mp2_par = np.zeros_like(q_mp2)

    # rebuild the raw 11-row layout that _pad_to_15 and
    # data_loading.make_feature_matrices expect:
    #   ρa ρb gaa gbb gab τa τb exx_a exx_b mp2_opp mp2_par
    # note the gbb/gab order swap relative to this file's own column
    # order: densities_ri.py writes gaa, gab, gbb (the physical,
    # DFTLayer-facing order), while the old on-disk convention that
    # _pad_to_15 expects is gaa, gbb, gab. The swap happens once here,
    # so no other part of the training pipeline needs to know about
    # this file's own column order.
    features = np.vstack((
        rho_a, rho_b, gaa, gbb, gab, tau_a, tau_b,
        exx_a, exx_b, mp2_opp, mp2_par
    )).astype(np.float32)  # shape (11, Ngrid)

    # ---------- weights ----------
    weights = np.loadtxt(weights_file, comments='#', dtype=np.float32)

    # ---------- reference energy ----------
    energies = _parse_energies_file(energies_file)
    if not energies['SCF_converged']:
        print(f"WARNING: {molecule} at {base} has SCF_converged=False; "
              f"training on this point uses an unconverged reference.")
    e_1e = np.float32(energies['E_bare'])

    return e_1e, features, weights

def build_feature_matrices(blocks, logical_mask):
    """Stack the selected feature blocks twice: alpha-beta order and
    beta-alpha order (each block tuple reversed), side by side along the
    grid axis. Returns an (n_feat, 2N) array."""
    ab_list, ba_list = [], []
    for idx, block in enumerate(blocks):
        if logical_mask[idx]:
            ab_list.extend(block)          # αβ in listed order
            ba_list.extend(block[::-1])    # βα (reverse the tuple)

    ab_array = np.array(ab_list)
    ba_array = np.array(ba_list)
    return np.concatenate((ab_array, ba_array), axis=1)

"""
Tiny regex helpers shared across modules.
"""
import re
from typing import List

_EXTRACT_RE = re.compile(r"\['([^']+)'\]")

def extract_mols(expr: str) -> List[str]:
    """Return ordered list of unique molecules appearing in `expr`."""
    seen, order = set(), []
    for m in _EXTRACT_RE.findall(expr):
        if m not in seen:
            seen.add(m)
            order.append(m)
    return order
