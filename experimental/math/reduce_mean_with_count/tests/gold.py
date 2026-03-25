import numpy as np
from ml_dtypes import bfloat16
def reduce_mean_with_count(x, count, count_sum, axes, keep_dims):
    x_count_sum = x * count / count_sum
    res = x_count_sum.sum(axis=tuple(axes))
    return [res]