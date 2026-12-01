"""
All I/O: reading grid points, assembling reaction objects,
and injecting D4 dispersion energies.

Data flow per molecule:
    _read_molecule (auxiliary_functions.py)  -> 11 x Ngrid features
    _pad_to_15                               -> 15 x Ngrid features
    make_feature_matrices                    -> network input (2N, n_feat)
                                                and DFT input (2N, 15)
The factor 2 comes from stacking the alpha-beta and the beta-alpha
ordered features (spin symmetrization; the two halves are averaged
after the network, see trainer.py).
"""
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import tensorflow as tf

from auxiliary_functions import _read_molecule, _pad_to_15, extract_mols
from dispersion import inject_dispersion_energies

Reaction = Tuple[str, str, str, tf.Tensor, Dict]  # type alias


def make_feature_matrices(x_train_full: np.ndarray, features) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert the raw feature matrix (N x 15, rows of _pad_to_15
    transposed) to the two model inputs: (2N, n_feat) and (2N, 15).

    The 15 columns are regrouped into 8 blocks,
        (ra, rb), (gaa, gab, gbb), (exx_a, exx_b), (ta, tb), (la, lb),
        (easr, ebsr), (mp2_opp,), (mp2_par,)
    features (8 booleans, FEATURES in calc.py) selects the blocks used
    as network input; the DFT input always contains all 15 columns in
    the order dft.make_exc_density_calc expects:
        ra rb gaa gab gbb exx_a exx_b ta tb la lb easr ebsr mp2_opp mp2_par
    Within every block the beta-alpha copy is the reversed tuple.
    (Historical name: earlier versions read a raw 28 x N matrix.)
    """
    from auxiliary_functions import _unstack_array, build_feature_matrices

    (ra, rb,
            gaa, gbb, gab,
            ta, tb,
            la, lb,
            easr, ebsr,
            exx_a, exx_b,
            mp2_opp, mp2_par) = (_unstack_array(x_train_full, axis=1))

    #(ra, gax, gay, gaz, la, ta, hxxa, hxya, hxza, hyya, hyza, hzza,
     #rb, gbx, gby, gbz, lb, tb, hxxb, hxyb, hxzb, hyyb, hyzb, hzzb,
     #ea, eb, easr, ebsr) = _unstack_array(raw28, axis=1)

    #gaa = gax * gax + gay * gay + gaz * gaz
    #gab = gax * gbx + gay * gby + gaz * gbz
    #gbb = gbx * gbx + gby * gby + gbz * gbz

    blocks = [
        (ra, rb),
        (gaa, gab, gbb),
        (exx_a, exx_b),
        (ta, tb),
        (la, lb),
        (easr, ebsr),
        (mp2_opp,),
        (mp2_par,)]


    ab_ba = build_feature_matrices(blocks, features)
    x_main = ab_ba.T                              # (2N, n_feat)
    x_feat = build_feature_matrices(blocks, [True]*8).T  # (2N, 15)
    return x_main, x_feat


def build_reaction_list(testset_objects: Dict, a1, a2, TESTSET_NAMES) -> List[Reaction]:
    """
    Iterate over every test-set and build the flat REACTIONS list expected
    by the training loop.

    One entry per reaction:
        (test set name, reaction key, stoichiometry expression,
         reference energy in kcal/mol, dispersion energies of the set)
    """
    reactions: List[Reaction] = []
    for ts_name in TESTSET_NAMES:
        ts = testset_objects[ts_name]

        # Compute and attach D4 dispersion contributions (in-place)
        inject_dispersion_energies(ts, ts_name, a1, a2,
                                   atoms=(ts_name == 'FracP'))

        for key, expr in ts.testset_calculations.items():
            reactions.append(
                (
                    ts_name,
                    key,
                    expr,
                    tf.constant(ts.exp_values[key], dtype=tf.float32),
                    ts.dispersion_energy_results
                )
            )

    return reactions


def read_grid_points_for_molecule(ts_name: str, molecule: str, TESTSET_PATHS):
    """
    Wrapper around `_read_molecule`: reads one molecule of a test set
    and pads its features to the 15 row layout expected by
    `make_feature_matrices`.

    Returns (E_bare in Hartree, features (15, Ngrid), weights (Ngrid,)).
    """
    e1e, feat, w = _read_molecule(
        path=TESTSET_PATHS[ts_name],
        molecule=molecule,
    )
    feat = _pad_to_15(feat)
    return e1e, feat, w
