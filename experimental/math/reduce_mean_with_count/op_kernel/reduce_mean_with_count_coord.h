/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file reduce_mean_with_count_coord.h
 * \brief Coordinate calculation operations for reduce_mean_with_count
 */

#ifndef __REDUCE_MEAN_WITH_COUNT_COORD_H__
#define __REDUCE_MEAN_WITH_COUNT_COORD_H__

#include "reduce_mean_with_count.h"

namespace NsReduceMeanWithCount {

template <typename T, typename DTYPE>
__aicore__ inline int64_t ReduceMeanWithCount<T,DTYPE>::GetInputGMPositionOnAxis(
    const DimCoordInfo* info, int64_t outer_pos, bool& incomplete)
{
    int64_t pos = 0;
    if (info->dimCount > 0) {
        // 大块坐标最低维可能对应多步
        int64_t outerDim0Len = ((info->len[0] + info->step0 - 1) / info->step0);
        int64_t k = outer_pos % outerDim0Len;
        if (info->incompleteOuterPos > 0 && k == info->incompleteOuterPos) {
            incomplete = true;
        }
        pos += outer_pos % outerDim0Len * info->stride[0];
        outer_pos /= outerDim0Len;

        for (int64_t i = 1; i < info->dimCount; i++) {
            pos += outer_pos % (info->len[i]) * info->stride[i];
            outer_pos /= info->len[i];
        }
    }
    return pos;
}

template <typename T, typename DTYPE>
__aicore__ inline int64_t ReduceMeanWithCount<T,DTYPE>::GetOutGMPositionOnAxis(
    int64_t outer_pos, bool& incomplete)
{
    const auto &info = tilingData->bigBlockACoordInfo;
    int64_t pos = 0;
    if (tilingData->bigBlockACoordInfo.dimCount>0) {
        // 大块坐标最低维可能对应多步
        int64_t outerDim0Len = ((info.len[0] + info.step0 - 1) / info.step0);
        int64_t k = outer_pos % outerDim0Len;
        if (info.incompleteOuterPos > 0 && k == info.incompleteOuterPos) {
            incomplete = true;
        }

        pos += outer_pos % outerDim0Len * tilingData->FA * tilingData->s;
        outer_pos /= outerDim0Len;

        for (int64_t i = 1; i < info.dimCount; i++) {
            pos += outer_pos % (info.len[i]) * info.stride[i];
            outer_pos /= info.len[i];
        }
    }
    return pos;
}

template <typename T, typename DTYPE>
__aicore__ inline int64_t ReduceMeanWithCount<T,DTYPE>::GetGMBeginPosition(
    const DimCoordInfo* aInfo, const DimCoordInfo* rInfo, int64_t outer_a, int64_t outer_r, bool& incomplete)
{
    return GetInputGMPositionOnAxis(aInfo, outer_a, incomplete) + GetInputGMPositionOnAxis(rInfo, outer_r, incomplete);
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_COORD_H__
