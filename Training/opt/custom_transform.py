# custom_transform.py
#
# Input transformations of the NN-LMF (first layer of the network,
# selected by INPUT_SQUEEZE in calc.py). The density features span many
# orders of magnitude; the logarithmic compression makes them usable as
# network inputs.

import tensorflow as tf

class SignedLogTransform(tf.keras.layers.Layer):
    """sign(x) * ln(1 + |x|); keeps the sign of the input (used in training)."""

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        eps = tf.constant(1e-16, dtype=inputs.dtype)   # absolute safety
        return tf.sign(inputs) * tf.math.log(tf.abs(inputs) + 1.0 + eps)

class AbsLogTransform(tf.keras.layers.Layer):
    """ln(1 + |x|); drops the sign of the input."""

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        eps = tf.constant(1e-16, dtype=inputs.dtype)   # absolute safety
        return tf.math.log(tf.math.abs(inputs) + 1.0 + eps)



class NoneTransform(tf.keras.layers.Layer):
    """Identity (no transformation)."""

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return inputs

