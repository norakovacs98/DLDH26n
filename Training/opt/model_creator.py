import os
import numpy as np
import tensorflow as tf
from tensorflow import keras as K
from tensorflow.keras import Model
from tensorflow.keras.layers import Dense
from tensorflow.keras import initializers
from tensorflow.keras.regularizers import l2
from typing import Optional
import custom_transform
from DFTlayer import DFTLayer


def load_turbomole_weights(model: Model, exx_file: str, mp2_file: str) -> None:
    """
    Load network weights from the two single-column TurboMole-format
    files written by Trainer.dump_branch_weights / CustomSaveCallback
    ({base}_exx_{epoch} and {base}_mp2_{epoch}) back into the Keras
    model. This is the exact inverse of dump_branch_weights:

      * Hidden Dense layers were written into BOTH files, as W.T
        flattened (one output neuron's incoming weights after the
        other), followed by the bias vector. They are read from the
        exx file, and the mp2 file is checked to contain the identical
        block (it must, since the trunk is shared).
      * 'exx_head' was written only into the exx file as W[:, 0]
        followed by b[0]; 'mp2_head' only into the mp2 file, same way.

    The files contain only the network. The DFTLayer parameters
    (scal_opp, scal_ss, c_opp, c_ss, nlx) are NOT in them and keep the
    values passed to ModelCreator.
    """
    # np.loadtxt handles the \r\n line endings written by csv.writer
    exx_vals = np.loadtxt(exx_file, dtype=np.float64).ravel()
    mp2_vals = np.loadtxt(mp2_file, dtype=np.float64).ravel()

    # read position in each file
    p_exx = 0
    p_mp2 = 0

    def _take(vals, pos, n, fname):
        # slice n values starting at pos, with an explicit length check
        # so an architecture mismatch gives a readable error instead of
        # a reshape error
        if pos + n > vals.size:
            raise ValueError(
                f"{fname}: needs at least {pos + n} values for the current "
                f"architecture, file has only {vals.size}")
        return vals[pos:pos + n]

    # model.layers is in topological order, the same order
    # dump_branch_weights iterated when writing the files
    for layer in model.layers:
        wb = layer.get_weights()
        if len(wb) != 2:            # skip Input, transforms, Concatenate, DFTLayer
            continue
        W, b = wb                   # W (n_in, n_out), b (n_out,)
        n_in, n_out = W.shape

        if layer.name == 'exx_head':
            v = _take(exx_vals, p_exx, n_in + 1, exx_file)
            p_exx += n_in + 1
            W_new = v[:n_in].reshape(n_in, 1)
            b_new = v[n_in:]
        elif layer.name == 'mp2_head':
            v = _take(mp2_vals, p_mp2, n_in + 1, mp2_file)
            p_mp2 += n_in + 1
            W_new = v[:n_in].reshape(n_in, 1)
            b_new = v[n_in:]
        else:
            # shared hidden layer: n_out rows of n_in weights, then n_out biases
            n = n_out * n_in + n_out
            v_exx = _take(exx_vals, p_exx, n, exx_file)
            v_mp2 = _take(mp2_vals, p_mp2, n, mp2_file)
            if not np.array_equal(v_exx, v_mp2):
                raise ValueError(
                    f"hidden layer '{layer.name}' differs between {exx_file} "
                    f"and {mp2_file}; the two files are not from the same model")
            p_exx += n
            p_mp2 += n
            # rows were written as columns of W, so reshape to (n_out, n_in)
            # and transpose back to Keras' (n_in, n_out)
            W_new = v_exx[:n_out * n_in].reshape(n_out, n_in).T
            b_new = v_exx[n_out * n_in:]

        layer.set_weights([W_new.astype(W.dtype), b_new.astype(b.dtype)])

    # every value in both files must have been consumed, otherwise the
    # files belong to a larger network than the one built here
    if p_exx != exx_vals.size or p_mp2 != mp2_vals.size:
        raise ValueError(
            f"architecture mismatch: used {p_exx}/{exx_vals.size} values of "
            f"{exx_file} and {p_mp2}/{mp2_vals.size} values of {mp2_file}")


class ModelCreator:
    """Builds the NN-LMF Keras model:

        inputs -> input transform -> (number_of_layers - 1) shared hidden
        Dense layers -> exx_head (f_x) and mp2_head (f_MP2) -> DFTLayer

    and optionally loads restart weights. create_model() returns a model
    with inputs [network features, 15 column feature matrix] and outputs
    [DFTLayer output (e_xc, f_x, f_MP2), (f_x, f_MP2)].
    """

    def __init__(
        self,
        num_inputs: int,
        input_squeeze: Optional[str],
        number_of_layers: int,
        hidden_units: int,
        activation_function_hidden: str,
        activation_function_output: str,
        l2_ratio: float,
        x_model: str,
        c_model: str,
        nlx: float = 1.0,
        scal_opp: np.ndarray = 1.0,
        scal_ss: np.ndarray = 1.0,
        c_ss: float = 0.038,
        c_opp: float = 0.0031,
        seed: int = 42,
        corr_train: bool = False,
        rs_model: bool = False,
        linear_scaling: str = 'm0p1',
        restart = None,
        qac = None,
        train_exx: bool = True,
        train_mp2: bool = True,
        n_train_opp: int = None,
        n_train_ss: int = None,
        train_c: bool = None,
        train_nn: bool = True,
    ):
        """
        Initialize the ModelCreator with parameters necessary
        for building the model.

        train_exx and train_mp2 are independent of corr_train.
        corr_train (passed straight through to DFTLayer as `train`)
        controls whether the trainable leading portion of scal_opp and
        scal_ss is trained. train_exx and train_mp2 control whether
        the network's own EXX/n-LMF head and MP2 head, respectively,
        are trained. All can be set independently.

        n_train_opp, n_train_ss: how many LEADING entries of scal_opp
        / scal_ss are trainable; the rest stay fixed at the value
        given in scal_opp / scal_ss. None (the default) trains every
        entry, matching the previous behaviour.

        train_c: independent trainable flag for c_opp and c_ss. None
        (the default) falls back to corr_train, matching the previous
        behaviour where c_opp/c_ss were trained together with
        scal_opp/scal_ss. Set it to False explicitly to keep c_opp and
        c_ss fixed while still training scal_opp/scal_ss.

        train_nn: master switch for the whole network. False freezes
        ALL Dense layers (shared hidden trunk AND both heads), so the
        n-LMF is fixed at the initial / restart weights and only the
        DFTLayer parameters (scal_opp, scal_ss, c_opp, c_ss, controlled
        by corr_train, n_train_opp, n_train_ss, train_c) can be
        trained. train_exx / train_mp2 only freeze the heads, the
        hidden trunk stays trainable with them; train_nn=False is
        needed to switch the network off completely.

        restart: either
          * a tuple/list (exx_file, mp2_file) of TurboMole-format
            weight files, loaded with load_turbomole_weights, or
          * a single path to a Keras weights file (old behaviour,
            model.load_weights), or
          * None / a non-existing path: train from scratch.
        """
        self.num_inputs = num_inputs
        self.input_squeeze = input_squeeze
        self.number_of_layers = number_of_layers
        self.hidden_units = hidden_units
        self.activation_function_hidden = activation_function_hidden
        self.activation_function_output = activation_function_output
        self.l2_ratio = l2_ratio
        self.nlx = nlx
        self.scal_opp = scal_opp
        self.scal_ss = scal_ss
        self.c_ss = c_ss
        self.c_opp = c_opp
        self.corr_train = corr_train
        self.x_model = x_model
        self.c_model = c_model
        self.seed = seed
        self.rs_model = rs_model
        self.restart = restart
        self.qac = qac
        self.linear_scaling = linear_scaling
        self.train_exx = train_exx
        self.train_mp2 = train_mp2
        self.n_train_opp = n_train_opp
        self.n_train_ss = n_train_ss
        self.train_c = train_c
        self.train_nn = train_nn

    def create_model(self) -> Model:
        # Create the input placeholder
        inputs = tf.keras.Input(shape=(self.num_inputs,))
        features_input = tf.keras.Input(shape=(15,), name="features_input")

        # Optional input transforms
        x = inputs
        if self.input_squeeze is None:
            x = custom_transform.NoneTransform()(x)
        elif self.input_squeeze == "SignedLogTransform":
            x = custom_transform.SignedLogTransform()(x)
        elif self.input_squeeze == "AbsLogTransform":
            x = custom_transform.AbsLogTransform()(x)

        # Hidden Dense layers, shared by both heads. They are trainable
        # only if train_nn is True; train_exx / train_mp2 do not affect
        # them.
        for _ in range(self.number_of_layers - 1):
            x = Dense(
                self.hidden_units,
                activation=self.activation_function_hidden,
                kernel_initializer=initializers.glorot_uniform(seed=self.seed),
                kernel_regularizer=l2(self.l2_ratio),
                dtype='float32',
                trainable=self.train_nn,
            )(x)

        # Final layer, split into two separate Dense(1) heads instead
        # of one Dense(2) layer, so each head's `trainable` flag can be
        # set independently. Keras can only freeze or train a whole
        # layer at once, so a single Dense(2) layer could not have one
        # output column trained and the other frozen.
        #
        # Column order matches DFTLayer.call, which reads
        # nn_output[:, 0] as lmf_x (the EXX / n-LMF head) and
        # nn_output[:, 1] as lmf_mp2 (the MP2 head), so exx_head is
        # concatenated first, mp2_head second.
        #
        # The two heads use different seeds (self.seed and
        # self.seed + 1). Using the same seed for both would have
        # initialized them to identical weights, since they have the
        # same input shape and the same initializer; this was not a
        # concern for the previous single Dense(2) layer, since one
        # weight matrix naturally gave each output column its own
        # column of the kernel. This does mean a run started from
        # scratch here will not reproduce the exact initial weights of
        # a run made with the old, single-Dense(2) version at the same
        # seed.
        exx_head = Dense(
            1,
            activation=self.activation_function_output,
            kernel_regularizer=l2(self.l2_ratio),
            kernel_initializer=initializers.glorot_uniform(seed=self.seed),
            dtype='float32',
            name='exx_head',
            # frozen if the whole network is switched off
            trainable=self.train_nn and self.train_exx,
        )(x)
        mp2_head = Dense(
            1,
            activation=self.activation_function_output,
            kernel_regularizer=l2(self.l2_ratio),
            kernel_initializer=initializers.glorot_uniform(seed=self.seed + 1),
            dtype='float32',
            name='mp2_head',
            # frozen if the whole network is switched off
            trainable=self.train_nn and self.train_mp2,
        )(x)
        x = tf.keras.layers.Concatenate(axis=-1, name='heads_concat')(
            [exx_head, mp2_head])

        if (self.linear_scaling=='m1p1'):
            x = 2.0 * x - 1.0 
        elif (self.linear_scaling=='m0p1'):
            pass

        # Pass through DFTLayer
        outputs = DFTLayer(
            name='dft_layer',
            scal_opp=self.scal_opp,
            scal_ss=self.scal_ss,
            c_ss=self.c_ss,
            c_opp=self.c_opp,
            nlx=self.nlx,
            train=self.corr_train,
            x_model=self.x_model,
            c_model=self.c_model,
            rs_model=self.rs_model,
            qac = self.qac,
            n_train_opp=self.n_train_opp,
            n_train_ss=self.n_train_ss,
            train_c=self.train_c,
        )([x, features_input])

        # Build the model with multiple outputs: [xc_density, nLMF], 
        # nLMF is x here
        model = Model(inputs=[inputs, features_input], outputs=[outputs,x])

        # load old weights
        #if (self.restart is not None):
         #   model.load_weights(self.restart, skip_mismatch=True)
        if isinstance(self.restart, (tuple, list)):
            # TurboMole-format restart: (exx_file, mp2_file)
            exx_file, mp2_file = self.restart
            for f in (exx_file, mp2_file):
                if not os.path.isfile(f):
                    raise FileNotFoundError(f"restart file not found: {f}")
            print(f"[info] restoring TurboMole weights from {exx_file} and {mp2_file}")
            load_turbomole_weights(model, exx_file, mp2_file)
        elif self.restart and os.path.isfile(self.restart):
            print(f"[info] restoring weights from {self.restart}")
            model.load_weights(self.restart, skip_mismatch=True)
        else:
            print("[info] no restart file supplied – training from scratch")
            if not self.train_nn:
                # a frozen, randomly initialized network gives a random
                # n-LMF; training B97 on top of it is meaningless
                print("[warn] train_nn=False without restart weights: the "
                      "n-LMF is frozen at RANDOM initial weights")

        # report what is actually trained
        names = [v.name for v in model.trainable_variables]
        n_par = int(sum(np.prod(v.shape) for v in model.trainable_variables))
        print(f"[info] trainable variables ({len(names)}, {n_par} parameters): "
              f"{names}")
      #  # Compile model
      #  model.compile(
      #      optimizer=K.optimizers.Adam,
      #  )

        return model
