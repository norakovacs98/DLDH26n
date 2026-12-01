"""
Training loop for the NN-LMF double hybrid (exx head + mp2 head)
with trainable B97 correlation parameters.

The loss is built in the same way as in trainer_lh.py (scale based
weighting per test set):

Loss of one optimizer step over the reactions B of the step:

    L = 1/|B| * sum_{j in B} [ s_p(j) / N_p(j) * |err_j|
                               + neg_punish * pen_j ]

    p(j) : test set of reaction j
    s_p  : scale of test set p, scale.get(p, 1.0); for sets named
           'X_diet' additionally multiplied by scale.get('diet', 1.0)
           (same as the 'd100' meta scale in trainer_lh.py)
    N_p  : number of reactions of test set p
    pen_j: mean over all grid points of the reaction of
           relu(-lmf(r))^2, where lmf(r) is the mean of the ab and ba
           halves (same as in trainer_lh.py)

With n_minibatches = 1 (default) B contains all reactions, so

    L = 1/N_all * sum_p s_p * MAD_p + penalty

The relative weight of the sets is therefore given only by SCALE.
WTMAD-2 of the '_diet' sets is still computed, but only for reporting.

The loop evaluates one reaction at a time (one grid in memory), sums
the gradients over the reactions of the step and makes one optimizer
step per part of the epoch.
"""
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import csv
import numpy as np
import psutil
import tensorflow as tf
import logging
from data_loading import (build_reaction_list, make_feature_matrices,
                          read_grid_points_for_molecule)
from auxiliary_functions import extract_mols
from callbacks import PrintMeanPredictionCallback

Reaction = Tuple[str, str, str, tf.Tensor, Dict]


# ----------------------------------------------------------------------
# GMTKN55 reference data for WTMAD-2
# ----------------------------------------------------------------------
# mean of the 55 subset mean absolute reference energies (kcal/mol)
GMTKN55_AVG_ABS = 56.84

# mean absolute reference energy |dE| of every full GMTKN55 subset
# (kcal/mol), keyed by the set names used in this code base
# (W411 = W4-11, MB1643 = MB16-43). Override via mean_abs_ref.
GMTKN55_MEAN_ABS = {
    'W411': 306.91, 'G21EA': 33.62, 'G21IP': 257.61, 'DIPCS10': 654.26,
    'PA26': 189.05, 'SIE4x4': 33.72, 'ALKBDE10': 100.69, 'YBDE18': 49.28,
    'AL2X6': 35.88, 'HEAVYSB11': 58.02, 'NBPRC': 27.71, 'ALK8': 62.60,
    'RC21': 35.70, 'G2RC': 51.26, 'BH76RC': 21.39, 'FH51': 31.01,
    'TAUT15': 3.05, 'DC13': 54.98, 'MB1643': 414.73, 'DARC': 32.47,
    'RSE43': 7.60, 'BSR36': 16.20, 'CDIE20': 4.06, 'ISO34': 14.57,
    'ISOL24': 21.92, 'C60ISO': 98.25, 'PArel': 4.63, 'BH76': 18.61,
    'BHPERI': 20.87, 'BHDIV10': 45.33, 'INV24': 31.85, 'BHROT27': 6.27,
    'PX13': 33.36, 'WCPT18': 34.99, 'RG18': 0.58, 'ADIM6': 3.36,
    'S22': 7.30, 'S66': 5.47, 'HEAVY28': 1.24, 'WATER27': 81.14,
    'CARBHB12': 6.04, 'PNICO23': 4.27, 'HAL59': 4.59, 'AHB21': 22.49,
    'CHB6': 26.79, 'IL16': 109.04, 'IDISP': 14.22, 'ICONF': 3.27,
    'ACONF': 1.83, 'AMINO20x4': 2.44, 'PCONF21': 1.62, 'MCONF': 4.97,
    'SCONF': 4.60, 'UPU23': 5.72, 'BUT14DIOL': 2.80,
}


def gmtkn55_base_name(ts_name: str) -> str:
    """'ACONF_diet' -> 'ACONF'."""
    return ts_name[:-len('_diet')] if ts_name.endswith('_diet') else ts_name


def write_branch_weights(model, base: str, epoch_num) -> None:
    """
    Writes two single column files in TurboMole format:
        {base}_exx_{epoch_num}
        {base}_mp2_{epoch_num}
    Hidden layers (shared trunk) are written into both files: each
    kernel column (W.T rows), then the bias. The heads 'exx_head' and
    'mp2_head' are identified by name; each goes into its own file
    only (kernel column W[:, 0], then bias b[0]).
    If the model has no mp2_head, the mp2 file is not written.
    """
    rows_exx, rows_mp2 = [], []
    has_mp2 = False

    for layer in model.layers:
        Wb = layer.get_weights()
        # only Dense layers have exactly (kernel, bias)
        if len(Wb) != 2:
            continue
        W, b = Wb  # W (in, out), b (out,)

        if layer.name == 'exx_head':
            rows_exx.append(W[:, 0])
            rows_exx.append(np.array([b[0]]))
        elif layer.name == 'mp2_head':
            has_mp2 = True
            rows_mp2.append(W[:, 0])
            rows_mp2.append(np.array([b[0]]))
        else:
            # hidden layer, shared by both heads
            for col in W.T:
                rows_exx.append(col)
                rows_mp2.append(col)
            rows_exx.append(b)
            rows_mp2.append(b)

    outputs = [('_exx_', rows_exx)]
    if has_mp2:
        outputs.append(('_mp2_', rows_mp2))

    # one value per line
    for tag, rows in outputs:
        fname = f"{base}{tag}{epoch_num}"
        with open(fname, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            for r in rows:
                for v in r:
                    w.writerow([f"{v:24.17E}"])


class Trainer:

    # Hartree to kcal/mol
    KCAL = tf.constant(627.5096080305927, dtype=tf.float32)

    def __init__(self, model, optimizer, testset_objects, s6, s8, a1, a2,
                 testset_names, testset_paths, features, neg_punish,
                 epochs, debug_print: bool = False,
                 scale: Dict[str, float] = None,
                 b97_only: bool = False,
                 n_minibatches: int = 1,
                 error_cap: Optional[float] = None,
                 mean_abs_ref: Dict[str, float] = None):
        """
        testset_names: all sets used. Every set enters the loss as
                       s_p * MAD_p / N_all (see module docstring).
        scale:         {set: s_p}; per reaction weight s_p / N_p as in
                       trainer_lh.py. Sets not in scale get 1.0.
        b97_only:      safety check: if True, training stops with an
                       error unless EVERY trainable variable belongs to
                       the DFT layer (B97 parameters), i.e. the network
                       (n-LMF) is completely frozen.
        n_minibatches: optimizer steps per epoch. 1 = loss is the exact
                       full loss over all reactions (default).
        error_cap:     optional cap of |err| in kcal/mol. None (default)
                       gives the true WTMAD-2.
        mean_abs_ref:  optional {GMTKN55 subset: E_i} overriding the
                       built in values.
        """
        self.model = model
        self.optimizer = optimizer
        self.s6 = s6
        self.s8 = s8
        self.epochs = epochs
        self.testset_paths = testset_paths
        self.testset_names = list(testset_names)
        self.features = features
        self.neg_punish = neg_punish
        self.n_minibatches = max(1, int(n_minibatches))
        self.error_cap = None if error_cap is None else float(error_cap)

        # GMTKN55 reference energies (built in values, optional override)
        self.mean_abs = dict(GMTKN55_MEAN_ABS)
        if mean_abs_ref:
            self.mean_abs.update(mean_abs_ref)

        # report which heads the model has (should be exx_head + mp2_head)
        layer_names = [layer.name for layer in self.model.layers]
        print(f"[info] heads in model: "
              f"exx_head={'exx_head' in layer_names}, "
              f"mp2_head={'mp2_head' in layer_names}")

        # check what will be trained
        tvars = self.model.trainable_variables
        if not tvars:
            raise ValueError("model has no trainable variables")
        if b97_only:
            dft_ids = {id(v) for v in
                       self.model.get_layer('dft_layer').trainable_weights}
            foreign = [v.name for v in tvars if id(v) not in dft_ids]
            if foreign:
                raise ValueError(
                    "b97_only=True, but these network variables are "
                    f"trainable: {foreign}; set train_nn=False in ModelCreator")
        print(f"[info] trained variables: {[v.name for v in tvars]}")

        # scale per test set (same lookup as trainer_lh.py)
        self.scale: Dict[str, float] = {
            k: float(v) for k, v in (scale or {}).items()}

        # reaction list of all sets
        self.reactions: List[Reaction] = build_reaction_list(
            testset_objects, a1, a2, self.testset_names)

        # N_p per set and N_all (all reactions)
        self.n_set: Dict[str, int] = defaultdict(int)
        for r in self.reactions:
            self.n_set[r[0]] += 1
        self.n_all = len(self.reactions)
        if self.n_all == 0:
            raise ValueError("no reactions found for the given test sets")

        # weight per reaction (trainer_lh.py convention):
        #   w_p = s_p / N_p  -> sum over the set gives s_p * MAD_p
        # the 1/|B| factor is applied in the training loop
        self.w_rxn: Dict[str, float] = {}
        for ts in self.testset_names:
            n_p = self.n_set.get(ts, 0)
            self.w_rxn[ts] = self._eff_scale(ts) / n_p if n_p > 0 else 0.0

        # sets for reporting only:
        #   diet sets ('_diet' suffix) -> WTMAD-2 (needs E_i)
        #   other sets with scale > 0  -> plain MAE in the log line
        self.diet_sets = [n for n in self.testset_names
                          if n.endswith('_diet') and self.n_set.get(n, 0) > 0
                          and gmtkn55_base_name(n) in self.mean_abs]
        self.n_tot = sum(self.n_set[n] for n in self.diet_sets)
        self.e_ref: Dict[str, float] = {
            ts: float(self.mean_abs[gmtkn55_base_name(ts)])
            for ts in self.diet_sets}
        self.mae_sets = [n for n in self.testset_names
                         if not n.endswith('_diet') and self._eff_scale(n) > 0.0]
        self._print_weight_table()

        self.process = psutil.Process(os.getpid())
        self.metric_cb = PrintMeanPredictionCallback("training_metrics.txt")
        self.metric_cb.set_model(self.model)
        # raw energy printout only if requested AND in the first two epochs
        self._debug_flag = bool(debug_print)
        self.debug_print = False

    def _eff_scale(self, ts_name: str) -> float:
        # same as trainer_lh._eff_scale_for_tsv_name: set scale
        # (default 1.0), times the meta scale 'diet' for '_diet' sets
        # (the counterpart of 'd100' for the 'd100_' sets there)
        sc = float(self.scale.get(ts_name, 1.0))
        if ts_name.endswith('_diet'):
            sc *= float(self.scale.get('diet', 1.0))
        return sc

    def _print_weight_table(self) -> None:
        # s_p, N_p and per reaction weight w_p = s_p / N_p of every set
        print(f"[info] scale based loss: N_all = {self.n_all}, "
              f"sets = {len(self.testset_names)}")
        for ts in self.testset_names:
            print(f"    {ts:18s} N = {self.n_set.get(ts, 0):4d}  "
                  f"scale = {self._eff_scale(ts):12.6f}  "
                  f"w_rxn = {self.w_rxn[ts]:.6e}")
        print(f"[info] WTMAD-2 (reporting only): N_tot = {self.n_tot}, "
              f"diet sets = {len(self.diet_sets)}")

    # ------------------------------------------------------------------
    # forward pass of one reaction
    # ------------------------------------------------------------------
    def _reaction_forward(self, batch: Reaction):
        """
        Returns the absolute error in kcal/mol (capped if error_cap is
        set) and the LMF values of both heads.
        """
        ts_name, _r_id, expr, exp_kcal, d4 = batch
        mols = extract_mols(expr)

        # stack the grids of all molecules of this reaction
        x_train_full = np.empty((0, 15), dtype=np.float32)
        w_lst, e1e_lst = [], []
        for mol in mols:
            e1e, feat, w, *_ = read_grid_points_for_molecule(
                ts_name, mol, self.testset_paths)
            x_train_full = np.concatenate((x_train_full, feat.T))
            w_lst.append(tf.constant(w, dtype=tf.float32))
            e1e_lst.append(tf.constant(e1e, dtype=tf.float32))
            # dispersion currently switched off

        # network input (ab + ba stacked) and full feature matrix
        xm_np, xf_np = make_feature_matrices(x_train_full, self.features)
        xm = tf.convert_to_tensor(xm_np, dtype=tf.float32)
        xf = tf.convert_to_tensor(xf_np, dtype=tf.float32)

        xc_block, lmf_ = self.model([xm, xf], training=True)

        # average the ab and ba halves: spin symmetrized e_xc(r)
        exc1, exc2 = tf.split(xc_block[:, 0:1], 2, axis=0)
        y_pred = (exc1 + exc2) / 2.0

        # molecular energies: E_bare + integral of e_xc
        offset = 0
        e_mol_pred = {}
        for idx, mol in enumerate(mols):
            npts = w_lst[idx].shape[0]
            exc_slice = tf.squeeze(y_pred[offset: offset + npts], axis=-1)
            offset += npts
            e_mol_pred[mol] = e1e_lst[idx] + tf.reduce_sum(exc_slice * w_lst[idx])

        # reaction energy from the stoichiometry expression
        expr_tf = expr
        for m in mols:
            expr_tf = expr_tf.replace(f"['{m}']", f"e_mol_pred['{m}']")
        e_react_pred = eval(expr_tf)
        pred_kcal = e_react_pred * self.KCAL

        # optional raw energy printout
        if self.debug_print:
            for mol, en in e_mol_pred.items():
                tf.print("raw", mol, en, summarize=-1)   # Hartree
            tf.print(_r_id, (tf.convert_to_tensor(0.0) + e_react_pred) * self.KCAL)

        err = tf.abs(pred_kcal - exp_kcal)
        if self.error_cap is not None:
            err = tf.minimum(err, self.error_cap)
        return err, lmf_

    # ------------------------------------------------------------------
    # gradient accumulation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _add_grads(accum, grads):
        # element wise sum; None (variable not reached) stays None until
        # a real gradient arrives
        if accum is None:
            return [None if g is None else tf.convert_to_tensor(g) for g in grads]
        out = []
        for a, g in zip(accum, grads):
            if g is None:
                out.append(a)
            elif a is None:
                out.append(tf.convert_to_tensor(g))
            else:
                out.append(a + tf.convert_to_tensor(g))
        return out

    def _apply_grads(self, accum, tvars) -> None:
        # one optimizer step; variables without gradient are left out
        pairs = [(g, v) for g, v in zip(accum, tvars) if g is not None]
        if pairs:
            self.optimizer.apply_gradients(pairs)

    # ------------------------------------------------------------------
    # training loop
    # ------------------------------------------------------------------
    def train(self, checkpoint_dir: Path = Path(".")):
        grad_debug_done = False
        for epoch in range(1, self.epochs + 1):
            self.debug_print = self._debug_flag and epoch <= 2
            random.shuffle(self.reactions)

            # split the epoch into n_minibatches parts (1 = all reactions)
            parts = [list(p) for p in np.array_split(
                np.arange(self.n_all), self.n_minibatches) if len(p) > 0]

            err_sum = defaultdict(float)   # sum of |err| per set (reporting)
            loss_epoch = 0.0               # sum of the step losses
            pen_epoch = 0.0                # sum of the step penalties
            tvars = self.model.trainable_variables

            for idx in parts:
                # |B|: number of reactions of this step (global_n in
                # trainer_lh.py); the whole step loss is divided by it
                n_part = len(idx)
                accum = None
                loss_step = 0.0
                pen_step = 0.0

                for j in idx:
                    batch = self.reactions[j]
                    ts_name = batch[0]
                    with tf.GradientTape() as tape:
                        err, lmf_ = self._reaction_forward(batch)
                        # loss term of this reaction: s_p / N_p * |err|,
                        # divided by |B| as in trainer_lh.py
                        wt_term = self.w_rxn[ts_name] * err / n_part
                        # negative LMF penalty as in trainer_lh.py: the
                        # ab and ba halves of lmf are averaged first,
                        # then relu(-lmf)^2 is averaged over all grid
                        # points of the reaction, divided by |B|
                        lmf_flat = tf.reshape(tf.cast(lmf_, tf.float32), [-1])
                        n_pts = tf.shape(lmf_flat)[0] // 2
                        lmf_pt = tf.reduce_mean(
                            tf.reshape(lmf_flat, [2, n_pts]), axis=0)
                        pen = self.neg_punish * tf.reduce_mean(
                            tf.square(tf.nn.relu(-lmf_pt))) / n_part
                        obj = wt_term + pen

                    grads = tape.gradient(obj, tvars)
                    if not grad_debug_done:
                        n_none = sum(g is None for g in grads)
                        logging.info("grad debug: %d/%d gradients are None",
                                     n_none, len(grads))
                        grad_debug_done = True

                    # sum of gradients = gradient of the full loss
                    accum = self._add_grads(accum, grads)
                    err_sum[ts_name] += float(err)
                    loss_step += float(wt_term)
                    pen_step += float(pen)

                # one optimizer step with the gradient of
                # L = 1/|B| sum_j [s_p/N_p |err_j| + neg_punish pen_j]
                self._apply_grads(accum, tvars)
                loss_epoch += loss_step
                pen_epoch += pen_step

            # per set MAD of the epoch
            mad = {ts: err_sum[ts] / self.n_set[ts]
                   for ts in self.testset_names if self.n_set.get(ts, 0) > 0}
            # WTMAD-2 of the diet sets (reporting only, not in the loss)
            wtmad2 = (sum(self.n_set[ts] * (GMTKN55_AVG_ABS / self.e_ref[ts]) * mad[ts]
                          for ts in self.diet_sets if ts in mad) / self.n_tot
                      if self.n_tot > 0 else 0.0)
            # data loss of the full epoch: 1/N_all sum_p s_p MAD_p
            data_loss = sum(self._eff_scale(ts) * m
                            for ts, m in mad.items()) / self.n_all

            # metrics for the callback (training_metrics.txt)
            metrics = {"WTMAD-2(diet)": wtmad2}
            for ts in self.mae_sets:
                metrics[f"MAE({ts})"] = mad.get(ts, 0.0)
            metrics["loss"] = data_loss
            self.model.MAE_train = metrics
            self.model.WTMAD_train = wtmad2

            self._log_epoch(epoch, mad, wtmad2,
                            loss_epoch / len(parts), pen_epoch / len(parts))
            self._log_b97_params(epoch)
            self.metric_cb.on_epoch_end(epoch, logs=None)

            # checkpoint at epoch 2 and every 50 epochs
            # (50, 100, 150, 200, ...)
            if epoch == 2 or epoch % 50 == 0:
                self._save_checkpoint(epoch, checkpoint_dir)

        # final TurboMole dump
        self.dump_branch_weights(
            self.model,
            base=str(checkpoint_dir / "final_weights"),
            epoch_num="final",
        )

    @staticmethod
    def dump_branch_weights(model, base: str, epoch_num):
        """Writes {base}_exx_{epoch_num} and {base}_mp2_{epoch_num}."""
        write_branch_weights(model, base, epoch_num)

    # ------------------------------------------------------------------
    # logging
    # ------------------------------------------------------------------
    def _log_epoch(self, epoch: int, mad: Dict[str, float], wtmad2: float,
                   loss_mean: float, pen_mean: float):
        """
        One line per epoch:
          WTMAD-2 of the diet sets (reporting only), MAE of every non
          diet set with scale > 0 (e.g. W417, BH76_full), data loss and
          LMF penalty. No per test set output for the diet sets.
        """
        ram = self.process.memory_info().rss / 1024**2
        parts = [f"Epoch {epoch:4d}/{self.epochs}",
                 f"WTMAD-2(diet) {wtmad2:8.4f}"]
        # plain mean absolute error of the non diet sets (without s_p)
        for ts in self.mae_sets:
            parts.append(f"MAE({ts}) {mad.get(ts, 0.0):8.4f}")
        # data loss 1/|B| sum_j s_p/N_p |err_j| (mean over the steps of
        # the epoch; with n_minibatches = 1 the loss of the step)
        parts.append(f"loss {loss_mean:8.4f}")
        parts.append(f"penalty {pen_mean:.2e}")
        parts.append(f"RAM {ram:7.1f} MB")
        print(" | ".join(parts) + "  (kcal/mol)", flush=True)

    def _log_b97_params(self, epoch: int, path: Path = Path("b97_parameters.txt")):
        """
        Appends the full scal_opp, scal_ss arrays and c_opp, c_ss to
        path, one line per epoch. Weights are looked up by name, since
        get_weights() orders trainable before non trainable weights,
        which would mix up the free/fixed parts.
        """
        dft_layer = self.model.get_layer('dft_layer')

        weight_by_name = {
            w.name.split('/')[-1].split(':')[0]: w.numpy()
            for w in dft_layer.weights
        }
        scal_opp = np.concatenate([weight_by_name['scal_opp_free'],
                                   weight_by_name['scal_opp_fixed']])
        scal_ss = np.concatenate([weight_by_name['scal_ss_free'],
                                  weight_by_name['scal_ss_fixed']])
        c_opp = weight_by_name['c_opp']
        c_ss = weight_by_name['c_ss']

        write_header = not path.exists()
        with open(path, 'a') as f:
            if write_header:
                header = (
                    ['epoch']
                    + [f'scal_opp_{i}' for i in range(len(scal_opp))]
                    + [f'scal_ss_{i}' for i in range(len(scal_ss))]
                    + ['c_opp', 'c_ss']
                )
                f.write(' '.join(header) + '\n')

            values = (
                [str(epoch)]
                + [f'{v:.10e}' for v in scal_opp]
                + [f'{v:.10e}' for v in scal_ss]
                + [f'{c_opp[0]:.10e}', f'{c_ss[0]:.10e}']
            )
            f.write(' '.join(values) + '\n')

    def _save_checkpoint(self, epoch: int, checkpoint_dir: Path):
        # TurboMole format weights of both branches
        self.dump_branch_weights(
            self.model,
            base=str(checkpoint_dir / "weights_epoch"),
            epoch_num=epoch
        )
        print(f" -> wrote weights_epoch_exx_{epoch}  weights_epoch_mp2_{epoch}")
