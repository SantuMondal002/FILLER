#!/usr/bin/env python3

"""Data Imputation using G-NeuroDAVIS"""

__all__ = [
    "batched_call", "masked_loss", "Imputer",
]

from sklearn.utils import gen_batches
from tensorflow import concat as tf_concat
from keras import ops
from keras.losses import mean_squared_error as mse
from keras.random import uniform


def batched_call(function, data, *args, batch_size=16, **kwargs):
    """
    Calls `function` on `data` in Multiple Batches
    """
    return tf_concat([
        function(data[batch_slice], *args, **kwargs)
            for batch_slice in gen_batches(data.shape[0], batch_size)], axis=0)


def masked_loss(x_intact, x_missing, lossfunc=mse):
    """
    Calculates NaN-masked Loss between `x_intact` and `x_missing`
    """
    mask = ops.isnan(x_missing)
    return lossfunc(ops.multiply(x_intact, ~mask), ops.nan_to_num(x_missing))


class Imputer:
    """
    Data Imputation using G-NeuroDAVIS
    """
    def __init__(
        self, decoder, embeddings, *,
        batch_size=16, lossfunc=mse, num_iters=25, num_points=256, seed=None,
    ):
        self.decoder    = decoder
        self.batch_size = batch_size
        self.lossfunc   = lossfunc
        self.num_iters  = num_iters
        self.num_points = num_points
        self.seed       = seed

        self._x_min, self._y_min = embeddings.min()
        self._x_max, self._y_max = embeddings.max()

    def impute(self, a, /):
        """
        Imputes all Missing Values in `a`
        """
        x_min, y_min = self._x_min, self._y_min
        x_max, y_max = self._x_max, self._y_max

        point_min = None

        for _ in range(self.num_iters):

            points = uniform(
                shape=(self.num_points, 2),
                minval=(x_min, y_min), maxval=(x_max, y_max), seed=self.seed,
            )
            if point_min is not None:
                points = tf_concat((points[:-1], point_min[None, :]), axis=0)

            recons = batched_call(
                self.decoder, points, training=False, batch_size=self.batch_size)
            index_min = ops.argmin(masked_loss(recons, a, self.lossfunc))
            point_min = points[index_min]

            length = ops.abs(x_max - x_min) / 2
            height = ops.abs(y_max - y_min) / 2
            x_min  = ops.maximum(x_min, point_min[0] - length / 2)
            x_max  = ops.minimum(x_max, point_min[0] + length / 2)
            y_min  = ops.maximum(y_min, point_min[1] - height / 2)
            y_max  = ops.minimum(y_max, point_min[1] + height / 2)

            del points
            del recons

        return ops.add(
            ops.nan_to_num(a), ops.multiply(recons[index_min], ops.isnan(a)))
