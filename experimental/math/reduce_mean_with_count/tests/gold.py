import numpy as np
from ml_dtypes import bfloat16
def reduce_mean_with_count(x, count, count_sum, axes, keep_dims):
    original = x.dtype
    x, count, count_sum = x.astype(np.double), count.astype(np.double), count_sum.astype(np.double)
    x_count_sum = x * count / count_sum
    res = x_count_sum.sum(axis=tuple(axes)).astype(original)
    return [res]