import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer
from dft import make_exc_density_calc


class DFTLayer(Layer):
    """Keras layer that turns the two LMFs into e_xc on every grid point.

    Inputs:  [nn_output (batch, 2) = (f_x, f_MP2), features (batch, 15)]
    Output:  (batch, 3) = [e_xc, f_x, f_MP2]
    Holds the B97 correlation parameters (scal_opp, scal_ss, c_opp,
    c_ss) and the PBE/LDA exchange mixing nlx as layer weights, so they
    can be trained together with the network or kept fixed.
    """

    def __init__(
        self,
        scal_opp: np.ndarray,
        scal_ss: np.ndarray,
        c_opp: float,
        c_ss: float,
        nlx: float,
        train: bool,
        x_model: str,
        c_model: str,
        rs_model: bool,
        qac,
        n_train_opp: int = None,
        n_train_ss: int = None,
        train_c: bool = None,
        **kwargs
    ):
        """
        n_train_opp, n_train_ss: how many LEADING entries of scal_opp /
            scal_ss, respectively, are trainable. The remaining
            (trailing) entries stay fixed at whatever value is passed
            in via scal_opp / scal_ss, never trained. None (the
            default) means "all entries trainable", i.e. the previous
            behaviour, with no split at all.

        train_c: independent trainable flag for c_opp and c_ss. None
            (the default) falls back to the same flag as `train`, i.e.
            the previous behaviour, where c_opp/c_ss were trained or
            frozen together with scal_opp/scal_ss. Set this explicitly
            (e.g. False) to decouple c_opp/c_ss from `train` and from
            n_train_opp/n_train_ss, so scal_opp/scal_ss can be trained
            while c_opp/c_ss stay fixed, or the other way around.
        """
        super().__init__(**kwargs)

        # Save initial values
        self.initial_scal_opp = scal_opp
        self.initial_scal_ss = scal_ss
        self.initial_c_opp = c_opp
        self.initial_c_ss = c_ss
        self.initial_nlx = nlx

        # Flags & functional choices
        self.trainable_params = train
        self.x_model = x_model
        self.c_model = c_model
        self.rs_model = rs_model
        self.qac = qac

        # How many leading entries of each scal array are trainable;
        # None means "all of them", matching the old behaviour.
        self.n_train_opp = (
            len(scal_opp) if n_train_opp is None else n_train_opp
        )
        self.n_train_ss = (
            len(scal_ss) if n_train_ss is None else n_train_ss
        )

        # c_opp/c_ss trainable flag, independent of `train` unless left
        # as None, in which case it falls back to `train` (old
        # behaviour: c_opp/c_ss trained together with scal_opp/scal_ss).
        self.train_c = train if train_c is None else train_c

        # We'll create actual tf.Variables in build()
        self.scal_opp_free = None
        self.scal_opp_fixed = None
        self.scal_ss_free = None
        self.scal_ss_fixed = None
        self.c_opp = None
        self.c_ss = None
        self.nlx = None


    def build(self, input_shape):
        n_opp = len(self.initial_scal_opp)
        n_ss = len(self.initial_scal_ss)
        k_opp = self.n_train_opp
        k_ss = self.n_train_ss

        # Opposite-spin scaling factors, split into a trainable leading
        # block (scal_opp_free, length k_opp) and a frozen trailing
        # block (scal_opp_fixed, length n_opp - k_opp), each keeping
        # the value supplied in scal_opp at that position. The two are
        # concatenated back into the full-length array in call().
        self.scal_opp_free = self.add_weight(
            name='scal_opp_free',
            shape=(k_opp,),
            initializer=tf.constant_initializer(self.initial_scal_opp[:k_opp]),
            trainable=self.trainable_params
        )
        self.scal_opp_fixed = self.add_weight(
            name='scal_opp_fixed',
            shape=(n_opp - k_opp,),
            initializer=tf.constant_initializer(self.initial_scal_opp[k_opp:]),
            trainable=False
        )

        # Same-spin scaling factors, split the same way.
        self.scal_ss_free = self.add_weight(
            name='scal_ss_free',
            shape=(k_ss,),
            initializer=tf.constant_initializer(self.initial_scal_ss[:k_ss]),
            trainable=self.trainable_params
        )
        self.scal_ss_fixed = self.add_weight(
            name='scal_ss_fixed',
            shape=(n_ss - k_ss,),
            initializer=tf.constant_initializer(self.initial_scal_ss[k_ss:]),
            trainable=False
        )

        # Opposite-spin correlation parameter (float), now controlled
        # by train_c, independent of scal_opp/scal_ss.
        self.c_opp = self.add_weight(
            name='c_opp',
            shape=(1,),
            initializer=tf.constant_initializer(self.initial_c_opp),
            trainable=self.train_c
        )

        # Same-spin correlation parameter (float), also controlled by
        # train_c.
        self.c_ss = self.add_weight(
            name='c_ss',
            shape=(1,),
            initializer=tf.constant_initializer(self.initial_c_ss),
            trainable=self.train_c
        )

        # Mixing fraction, here kept non-trainable
        self.nlx = self.add_weight(
            name='nlx',
            shape=(1,),
            initializer=tf.constant_initializer(self.initial_nlx),
            trainable=False
        )

        super().build(input_shape)

    @tf.function(reduce_retracing=True)
    def call(self, inputs: tuple[tf.Tensor, tf.Tensor], **kwargs) -> tf.Tensor:
        nn_output, features = inputs

        lmf_x   = nn_output[:, 0]          # keep them rank-2
        lmf_mp2 = nn_output[:, 1]

        # Reassemble the full-length scal_opp / scal_ss arrays from
        # their trainable and frozen parts, in the same order they
        # were split (leading = free, trailing = fixed), so
        # make_exc_density_calc sees the same shape (n_opp,) / (n_ss,)
        # tensors it always did.
        scal_opp = tf.concat([self.scal_opp_free, self.scal_opp_fixed], axis=0)
        scal_ss = tf.concat([self.scal_ss_free, self.scal_ss_fixed], axis=0)

        # Use the external function for XC density calculation

        self.exc_density_calc = make_exc_density_calc(
            x_model=self.x_model, 
            c_model=self.c_model,
            rs_model=self.rs_model,  
            scal_opp=scal_opp,
            scal_ss=scal_ss,
            c_ss=self.c_ss,
            c_opp=self.c_opp,
            nlx=self.nlx,
            qac=self.qac
        )

        xc_density = self.exc_density_calc(
            lmf_x, lmf_mp2,
            features
        )
        # Concatenate XC density with the original NN output
        #return tf.concat([xc_density, nn_output], axis=1)
        return tf.concat([xc_density, nn_output], axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0][0], 3)
