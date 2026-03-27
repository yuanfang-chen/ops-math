# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np


def _normalize_axes(axes_value, rank):
    if rank == 0:
        if axes_value:
            raise ValueError("标量输入仅允许空 axes")
        return tuple()

    if not axes_value:
        return tuple(range(rank))

    normalized = []
    seen = set()
    for axis in axes_value:
        axis = int(axis)
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            raise ValueError(f"非法 axis: {axis}, rank={rank}")
        if axis in seen:
            continue
        seen.add(axis)
        normalized.append(axis)
    normalized.sort()
    return tuple(normalized)


def _get_attr_value(attr_value, default=False):
    if attr_value is None:
        return default
    if isinstance(attr_value, dict):
        if "value" in attr_value:
            return attr_value["value"]
        return default
    return attr_value


def get_expect(x, axes, y=None, keep_dims=False, *args, **kwargs):
    x_value = np.asarray(x["value"])
    axes_value = np.asarray(axes["value"]).reshape(-1).tolist()
    keep_dims_value = bool(_get_attr_value(keep_dims, default=False))

    normalized_axes = _normalize_axes(axes_value, x_value.ndim)
    if x_value.ndim == 0:
        result = np.array(x_value, copy=True)
    else:
        max_value = np.max(x_value.astype(np.float32), axis=normalized_axes, keepdims=True)
        sum_value = np.sum(np.exp(x_value.astype(np.float32) - max_value), axis=normalized_axes, keepdims=True)
        result = np.log(sum_value) + max_value
        if not keep_dims_value:
            result = np.squeeze(result, axis=normalized_axes)
        result = result.astype(x_value.dtype, copy=False)
    return [result]
