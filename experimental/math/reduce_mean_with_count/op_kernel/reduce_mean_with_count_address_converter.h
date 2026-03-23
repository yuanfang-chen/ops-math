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

__aicore__ inline static int64_t GetPhysicalInputOffsetByARPos(ARPos pos, const ARsFAxis &axis)
{
    return GetPhysicalOffsetByQAxis(pos.A, axis.A_QAxis) + 
        GetPhysicalOffsetByQAxis(pos.R, axis.R_QAxis);
}


__aicore__ inline static PhysicalAddressBlock toPhysicalAddressBlockInput(
    const ARPos &pos, const ARsFAxis &axis
)
{
    PhysicalAddressBlock res;
    res.begin = GetPhysicalOffsetByQAxis(pos.A, axis.A_QAxis) + 
        GetPhysicalOffsetByQAxis(pos.R, axis.R_QAxis);
    bool isIncomplete = 
        (axis.isAIncomplete || axis.isRIncomplete) &&
        (res.begin / axis.f % axis.e + axis.s > axis.e);
    res.len = axis.sf[isIncomplete];
    return res;
}

__aicore__ inline static PhysicalAddressBlock toPhysicalAddressBlockOutput(
    const ARPos &pos, const ARsFAxis &axis
)
{
    PhysicalAddressBlock res;
    res.begin = GetPhysicalOutputOffsetByAAxis(pos.A, axis.A_QAxis);

    bool isAIncomplete = 
        (axis.isAIncomplete) &&
        (pos.A % axis.A_QAxis.len[0] + 1 == pos.A % axis.A_QAxis.len[0]);
    res.len = axis.sfa[isAIncomplete];
    return res;
}

__aicore__ inline static PhysicalAddressBlock toPhysicalAddressBlockOutput(
    size_t Apos, const ARsFAxis &axis
)
{
    PhysicalAddressBlock res;
    res.begin = GetPhysicalOutputOffsetByAAxis(Apos, axis.A_QAxis);

    bool isAIncomplete = 
        (axis.isAIncomplete) &&
        (Apos % axis.A_QAxis.len[0] + 1 == Apos % axis.A_QAxis.len[0]);
    res.len = axis.sfa[isAIncomplete];
    return res;
}

// 搬入数据按 R 为行 A 为列进行存储，便于单个核心Add
// 每行 s_nA 个大块，每个块对齐至 sF_AlignedToVectorW
__aicore__ inline static PhysicalAddressBlock toPhysicalAddressBlockStorage(
    ARPos pos, int64_t s_nA, const ARsFAxis &axis
)
{
    PhysicalAddressBlock res;
    res.begin = (pos.R * s_nA + pos.A) * axis.sf_AlignedToVectorW;
    
    
    bool isAIncomplete = 
        (axis.isAIncomplete) &&
        (pos.A % axis.A_QAxis.len[0] + 1 == pos.A % axis.A_QAxis.len[0]);
    res.len = axis.sf[isAIncomplete];
    return res;
}

__aicore__ inline static ARPos toARPos(
    const Method1Block &block, const Method1BlockAxis &axis1, int64_t n_R
)
{
    uint64_t A;
    uint64_t R;

    const int64_t nBigARounds = axis1.nBigARounds;
    int isBigARound = block.roundA < nBigARounds;

    const int64_t nBigRRounds = axis1.nBigRRounds;
    int isBigRRound = block.roundA < nBigRRounds;

    const int64_t nBigCores = axis1.nBigCores;

    constexpr int kSmall = 0, kBigIncrement = 1;

    A = axis1.ACountForRound[kSmall] * block.roundA +
        axis1.ACountForRound[kBigIncrement] * 
        AscendC::Std::min(nBigARounds, static_cast<int64_t>(block.roundA));

    R = axis1.RCountForCore[isBigRRound][kSmall] * block.blockIdx + 
        axis1.RCountForCore[isBigRRound][kBigIncrement] *
        AscendC::Std::min(nBigCores, static_cast<int64_t>(block.blockIdx)) +
        block.roundR * n_R;
    
    return ARPos{A,R};
}

__aicore__ inline static uint64_t toAPos(
    const Method1Block &block, const Method1BlockAxis &axis1
) {
    uint64_t A;

    const int64_t nBigARounds = axis1.nBigARounds;
    int isBigARound = block.roundA < nBigARounds;

    constexpr int kSmall = 0, kBigIncrement = 1;

    A = axis1.ACountForRound[kSmall] * block.roundA +
        axis1.ACountForRound[kBigIncrement] * 
        AscendC::Std::min(nBigARounds, static_cast<int64_t>(block.roundA));

        
    
    return A;
}

}

#endif