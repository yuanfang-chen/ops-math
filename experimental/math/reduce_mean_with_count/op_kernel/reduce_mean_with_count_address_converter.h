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
 * \file reduce_mean_with_count_address.h
 * \brief 处理各种复杂的地址
 */

#ifndef __REDUCE_MEAN_WITH_COUNT_ADDRESS_CONVERTER_H_INCLUDED__
#define __REDUCE_MEAN_WITH_COUNT_ADDRESS_CONVERTER_H_INCLUDED__

#include "kernel_operator.h"
#include "reduce_mean_with_count_address.h"
#include "reduce_mean_with_count_tiling_data.h"

namespace NsReduceMeanWithCount {
__aicore__ inline static int64_t GetPhysicalOffsetByQAxis(uint64_t Q, const QAxis &axis)
{
    int64_t res = 0;
    for (int64_t i = 0; i < axis.dimCount; i++) {
        res += (Q % axis.len[i]) * axis.stride[i];
        Q /= axis.len[i];
    }
    return res;
}

__aicore__ inline static int64_t GetPhysicalOutputOffsetByAAxis(uint64_t A, const AQAxis &axis)
{
    int64_t res = 0;
    for (int64_t i = 0; i < axis.dimCount; i++) {
        res += (A % axis.len[i]) * axis.out_stride[i];
        A /= axis.len[i];
    }
    return res;    
}

__aicore__ inline static int64_t GetPhysicalInputOffsetByARPos(ARPos pos, const ReduceMeanWithCountTilingData *tiling)
{
    return GetPhysicalOffsetByQAxis(pos.A, tiling->A_QAxis) + 
        GetPhysicalOffsetByQAxis(pos.R, tiling->R_QAxis);
}


__aicore__ inline static PhysicalAddressBlock toPhysicalAddressBlockInput(
    const ARPos &pos, const ReduceMeanWithCountTilingData *tiling
)
{
    PhysicalAddressBlock res;
    res.begin = GetPhysicalOffsetByQAxis(pos.A, tiling->A_QAxis) + 
        GetPhysicalOffsetByQAxis(pos.R, tiling->R_QAxis);
    bool isIncomplete = 
        (tiling->isAIncomplete || tiling->isRIncomplete) &&
        (res.begin / tiling->f % tiling->e + tiling->s > tiling->e);
    res.len = tiling->sf[isIncomplete];
    return res;
}

__aicore__ inline static PhysicalAddressBlock toPhysicalAddressBlockOutput(
    const ARPos &pos, const ReduceMeanWithCountTilingData *tiling
)
{
    PhysicalAddressBlock res;
    res.begin = GetPhysicalOutputOffsetByAAxis(pos.A, tiling->A_QAxis);

    bool isAIncomplete = 
        (tiling->isAIncomplete) &&
        (pos.A % tiling->A_QAxis.len[0] + 1 == pos.A % tiling->A_QAxis.len[0]);
    res.len = tiling->sfa[isAIncomplete];
    return res;
}

__aicore__ inline static PhysicalAddressBlock toPhysicalAddressBlockOutput(
    size_t Apos, const ReduceMeanWithCountTilingData *tiling
)
{
    PhysicalAddressBlock res;
    res.begin = GetPhysicalOutputOffsetByAAxis(Apos, tiling->A_QAxis);

    bool isAIncomplete = 
        (tiling->isAIncomplete) &&
        (Apos % tiling->A_QAxis.len[0] + 1 == Apos % tiling->A_QAxis.len[0]);
    res.len = tiling->sfa[isAIncomplete];
    return res;
}

// 搬入数据按 R 为行 A 为列进行存储，便于单个核心Add
// 每行 s_nA 个大块，每个块对齐至 sF_AlignedToVectorW
__aicore__ inline static PhysicalAddressBlock toPhysicalAddressBlockStorage(
    ARPos pos, int64_t s_nA, const ReduceMeanWithCountTilingData *tiling
)
{
    PhysicalAddressBlock res;
    res.begin = (pos.R * s_nA + pos.A) * tiling->sf_AlignedToVectorW;
    
    
    bool isAIncomplete = 
        (tiling->isAIncomplete) &&
        (pos.A % tiling->A_QAxis.len[0] + 1 == pos.A % tiling->A_QAxis.len[0]);
    res.len = tiling->sf[isAIncomplete];
    return res;
}


}

#endif