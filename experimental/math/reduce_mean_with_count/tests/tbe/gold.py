import numpy as np
from ml_dtypes import bfloat16
def reduce_mean_with_count(x, count, count_sum, axes, keep_dims):
    x, count, count_sum = x["value"], count["value"], count_sum["value"]
    original = x.dtype
    x, count, count_sum = x.astype(np.longdouble), count.astype(np.longdouble), count_sum.astype(np.longdouble)
    x_count_sum = x * count / count_sum
    res = x_count_sum.sum(axis=tuple(axes)).astype(original)
    return [res, ]