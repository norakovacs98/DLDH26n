# callbacks.py
#
# PrintMeanPredictionCallback is used by trainer.py to append the per
# epoch metrics to training_metrics.txt.
# CustomSaveCallback is not used by the current trainer.py (which writes
# the weight files itself, write_branch_weights); kept for older
# training scripts.

import os
import csv
import numpy as np
import tensorflow as tf

class PrintMeanPredictionCallback(tf.keras.callbacks.Callback):
    """
    Callback that writes all custom metrics stored in the 'MAE_train' dictionary
    to a file by converting their values to NumPy arrays.
    """
    def __init__(self, filename='training_metrics.txt'):
        super().__init__()
        self.filename = filename

    def on_epoch_end(self, epoch: int, logs=None):
        metrics_dict = getattr(self.model, 'MAE_train', {})
        metrics_numpy = {}
        for key, value in metrics_dict.items():
            try:
                metrics_numpy[key] = value.numpy()
            except Exception:
                metrics_numpy[key] = tf.keras.backend.get_value(value)
        msg = f"Epoch {epoch} | Training Metrics:\n"
        for key, val in metrics_numpy.items():
            msg += f"  {key}: {val}\n"
        with open(self.filename, 'a') as f:
            f.write(msg)

class CustomSaveCallback(tf.keras.callbacks.Callback):
    """
    Callback that saves network weights and biases in TurboMole format
    (one value per line) every `save_frequency` epochs, producing separate
    files for the exx and mp2 branches.
    """
    def __init__(self, base_output_path: str = "weights_epoch", save_frequency: int = 200):
        super().__init__()
        self.base_output_path = base_output_path
        self.save_frequency = save_frequency

    def on_epoch_end(self, epoch: int, logs=None):
        if (epoch + 1) % self.save_frequency != 0:
            return
        self._save_weights_turbomole(epoch + 1)

    def _save_weights_turbomole(self, epoch_num: int):
        """
        Extracts weights and biases from each Dense layer and writes two files:
          {base_output_path}_exx_{epoch_num}
          {base_output_path}_mp2_{epoch_num}
        Each as a single-column file (one float per line).

        The final layer used to be a single Dense(2) layer, identified
        here by out_dim == 2 (anything with out_dim > 2 was assumed to
        be a hidden layer), and split via its two kernel columns
        (Wt[0] -> exx, Wt[1] -> mp2). Since model_creator.py split that
        into two separate Dense(1) layers named 'exx_head' and
        'mp2_head', each now has out_dim == 1, which fails the old
        "> 2" check and falls into the two-column split branch, where
        Wt has only one row and Wt[1] does not exist, raising
        IndexError. Matching by layer name instead avoids depending on
        any output size at all, the same fix already applied to
        Trainer.dump_branch_weights in trainer.py, which does the
        equivalent job at epoch % 200 == 0 (one epoch offset from this
        callback's epoch + 1 == 0 mod 200; the two are redundant, see
        the note in trainer.py's docstring if this ever needs
        consolidating into one code path).
        """
        exx_rows = []
        mp2_rows = []
        for layer in self.model.layers:
            weights = layer.get_weights()
            if len(weights) != 2:
                continue
            W, b = weights  # W shape (in_dim, out_dim), b shape (out_dim,)

            if layer.name == 'exx_head':
                exx_rows.append(W[:, 0])
                exx_rows.append(np.array([b[0]]))
            elif layer.name == 'mp2_head':
                mp2_rows.append(W[:, 0])
                mp2_rows.append(np.array([b[0]]))
            else:
                # hidden layer, shared by both branches: duplicate
                # into both files
                for col in W.T:
                    exx_rows.append(col)
                    mp2_rows.append(col)
                exx_rows.append(b)
                mp2_rows.append(b)

        # Write exx file
        fname_exx = f"{self.base_output_path}_exx_{epoch_num}"
        with open(fname_exx, 'w', newline='', encoding='utf-8') as f_exx:
            writer = csv.writer(f_exx)
            for row in exx_rows:
                for val in row:
                    writer.writerow([f"{val:24.17E}"])
        # Write mp2 file
        fname_mp2 = f"{self.base_output_path}_mp2_{epoch_num}"
        with open(fname_mp2, 'w', newline='', encoding='utf-8') as f_mp2:
            writer = csv.writer(f_mp2)
            for row in mp2_rows:
                for val in row:
                    writer.writerow([f"{val:24.17E}"])
