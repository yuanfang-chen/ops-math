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

__aicore__ inline static int64_t GetPhysicalOffsetByARPos(ARPos pos, const ARsFAxis &axis)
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
        (res.begin / axis.F % axis.e + axis.s > axis.e);
    res.len = axis.sF[isIncomplete];
    return res;
}

__aicore__ inline static PhysicalAddressBlock toPhysicalAddressBlockOutput(
    const ARPos &pos, const ARsFAxis &axis
)
{
    PhysicalAddressBlock res;
    res.begin = GetPhysicalOffsetByQAxis(pos.A, axis.A_QAxis);

    bool isAIncomplete = 
        (axis.isAIncomplete) &&
        (res.begin / axis.F % axis.e + axis.s > axis.e);
    res.len = axis.sFA[isAIncomplete];
    return res;
}

// 搬入数据按 R 为行 A 为列进行存储，便于单个核心Add
// 每行 s_nA 个大块，每个块对齐至 sF_AlignedToVectorW
__aicore__ inline static PhysicalAddressBlock toPhysicalAddressBlockStorage(
    ARPos pos, int64_t s_nA, const ARsFAxis &axis
)
{
    PhysicalAddressBlock res;
    res.begin = (pos.R * s_nA + pos.A) * axis.sF_AlignedToVectorW;
    bool isAIncomplete = 
        (axis.isAIncomplete) &&
        (res.begin / axis.F % axis.e + axis.s > axis.e);
    res.len = axis.sF[isAIncomplete];
    return res;
}

__aicore__ inline static PhysicalAddressBlock toPhysicalAddressBlockStorageReducedAlignA(
    const ARPos &pos, const Method1BlockAxis &axis1, const ARsFAxis &axis
)
{
    PhysicalAddressBlock res;
    // 大R轮大核
    res.begin = pos.A * axis.sFA_AlignedToVectorW;
    bool isAIncomplete = 
        (axis.isAIncomplete) &&
        (res.begin / axis.F % axis.e + axis.s > axis.e);
    res.len = axis.sFA[isAIncomplete];
    return res;
}

__aicore__ inline static ARPos toARPos(
    const Method1Block &block, const Method1BlockAxis &axis1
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
        AscendC::Std::min(nBigARounds, block.roundA);

    R = axis1.RCountForCore[isBigRRound][kSmall] * block.blockIdx + 
        axis1.RCountForCore[isBigRRound][kBigIncrement] *
        AscendC::Std::min(nBigCores, block.blockIdx) +
        block.roundR * axis1.RCountForCompleteRound;
    
    return ARPos{A,R};
}

}

#endif