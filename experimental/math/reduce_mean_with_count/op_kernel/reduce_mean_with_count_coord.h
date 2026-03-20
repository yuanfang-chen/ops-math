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
__aicore__ inline int64_t ReduceMeanWithCount<T,DTYPE>::GetInputGMOffsetByQ(
    const QCoordInfo* info, int64_t Q, bool& incomplete)
{
    int64_t pos = 0;
    if (info->dimCount > 0) {
        // 大块坐标最低维可能对应多步
        int64_t es = ((info->len[0] + info->step0 - 1) / info->step0);
        int64_t indexOnDimES = Q % es;
        if (info->incompleteOuterPos > 0 && indexOnDimES == info->incompleteOuterPos) {
            incomplete = true;
        }
        
        // 因为不会加 dim[es] 中 indexOnDimES = ceil(e/s)（最后一块）的长度
        // 真正的长度是在更高维加的
        // 所以不需要特殊处理
        pos += indexOnDimES * info->strideInputGM[0];
        Q /= es;

        for (int64_t i = 1; i < info->dimCount; i++) {
            pos += (Q % info->len[i]) * info->strideInputGM[i];
            Q /= info->len[i];
        }
    }
    return pos;
}

template <typename T, typename DTYPE>
__aicore__ inline int64_t ReduceMeanWithCount<T,DTYPE>::GetOutGMOffsetByQ(
    int64_t Q, bool& incomplete)
{
    const auto &info = tilingData->qACoordInfo;
    if (tilingData->qACoordInfo.dimCount>0) {
        // 大块坐标最低维可能对应多步
        int64_t es = ((info.len[0] + info.step0 - 1) / info.step0);
        int64_t indexOnDimES = Q % es;
        if (info.incompleteOuterPos > 0 && indexOnDimES == info.incompleteOuterPos) {
            incomplete = true;
        }

        return indexOnDimES * tilingData->sFA + (Q/es) * tilingData->ssFA;
    }
    return 0;
}

// 输出GM上对应QA、QR的小块起始位置，判断该小块是否完整
template <typename T, typename DTYPE>
__aicore__ inline int64_t ReduceMeanWithCount<T,DTYPE>::GetInputGMSmallBlockBeginPosition(
    int64_t GM_Q_A, int64_t GM_Q_R, bool& incomplete
)
{
    return GetInputGMOffsetByQ(&tilingData->qACoordInfo, GM_Q_A, incomplete) + GetInputGMOffsetByQ(&tilingData->qRCoordInfo, GM_Q_R, incomplete);
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_COORD_H__
