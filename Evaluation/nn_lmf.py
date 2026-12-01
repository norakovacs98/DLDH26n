# nn_lmf.py  ───────────────────────────────────────────────────────────
#
# Neural network local mixing functions (NN-LMF) of the doubly local
# double hybrid.
#
# The network maps the 7 semilocal density features of a grid point,
#     [rho_a, rho_b, gaa, gab, gbb, tau_a, tau_b]   (signed-log transformed)
# to two local mixing functions in [0, 1]:
#     f_x    weight of exact exchange   (1 - f_x on PBE exchange)
#     f_mp2  weight of MP2 correlation  (1 - f_mp2 on B97 correlation)
#
# Architecture (defaults): 7 inputs -> 3 dense hidden layers of 128
# GELU units -> 2 sigmoid outputs.
#
# The trained parameters are stored as two flat text files (one number
# per line), written by the training code:
#     <base>_exx_<suffix>   hidden layers + output column of f_x
#     <base>_mp2_<suffix>   (hidden layers) + output column of f_mp2
# The hidden layers are taken from the exx file only; from the mp2 file
# only the output weights of f_mp2 are read (at the same offset).

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models  import Model

def build(hidden=128, layers=4):
    """Build the NN-LMF model (untrained).

    hidden : units per hidden layer
    layers : number of Dense layers including the output layer
             (layers - 1 hidden layers)
    Returns a Keras Model with input shape (7,) and output (f_x, f_mp2).
    """
    xin = Input(shape=(7,))
    x   = xin
    for _ in range(layers-1):
        x = Dense(hidden, activation='gelu', dtype='float32')(x)
    x = Dense(2, activation='sigmoid', dtype='float32')(x)   # [f_x, f_mp2]
    return Model(xin, x, name="NN_LMF")
def load_turbomole(model, base, suffix='100'):
    """Load trained weights from the flat text files into model (in place).

    base   : path prefix, e.g. './weights_epoch'
    suffix : epoch tag, the files read are f'{base}_exx_{suffix}' and
             f'{base}_mp2_{suffix}'
    Layout of a file: for every layer the weight matrix W (column-major,
    Fortran order) followed by the bias b. The output layer is stored
    as a single column (one output per file).
    """
    # Load EXX and MP2 weights separately
    flat_exx = np.loadtxt(f'{base}_exx_{suffix}')
    flat_mp2 = np.loadtxt(f'{base}_mp2_{suffix}')

    layers = model.layers[1:]  # skip Input
    pos = 0                    # read position in the flat arrays
    for layer in layers[:-1]:  # hidden layers
        W, b = layer.get_weights()
        wsize, bsize = W.size, b.size

        # Read weights using Fortran order!
        W[:] = flat_exx[pos:pos+wsize].reshape(W.shape, order='F')
        b[:] = flat_exx[pos+wsize:pos+wsize+bsize]
        layer.set_weights([W, b])
        pos += wsize + bsize

    # Final layer: load both EXX and MP2 halves
    # (output 0 = f_x from the exx file, output 1 = f_mp2 from the mp2 file)
    W, b = layers[-1].get_weights()
    n_in = W.shape[0]

    W[:, 0] = flat_exx[pos         : pos + n_in]
    b[0]    = flat_exx[pos + n_in]
    W[:, 1] = flat_mp2[pos         : pos + n_in]
    b[1]    = flat_mp2[pos + n_in]

    layers[-1].set_weights([W, b])
