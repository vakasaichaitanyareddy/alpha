"""Shared compiled inference path for the landmark classifier."""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np


def build_compiled_landmark_inference(model, feature_dim: int) -> Tuple[Callable, bool]:
    """Return a warmed, fixed-shape logits/probabilities runner and output type.

    Both the webcam and benchmark use this function so measured model latency
    matches the runtime path. ``uses_logits`` is false for older checkpoints
    whose model output is already softmax probabilities.
    """
    import tensorflow as tf

    try:
        output_model = tf.keras.Model(inputs=model.input, outputs=model.get_layer("logits").output)
        uses_logits = True
    except ValueError:
        output_model = model
        uses_logits = False

    @tf.function(
        input_signature=[tf.TensorSpec(shape=(1, feature_dim), dtype=tf.float32)],
        reduce_retracing=True,
    )
    def infer_one(features):
        return output_model(features, training=False)

    infer_one(np.zeros((1, feature_dim), dtype=np.float32)).numpy()
    return infer_one, uses_logits
