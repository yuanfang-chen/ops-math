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
 * \brief 各种复杂的地址
 */

#ifndef __REDUCE_MEAN_WITH_COUNT_ADDRESS_H_INCLUDED__
#define __REDUCE_MEAN_WITH_COUNT_ADDRESS_H_INCLUDED__

static constexpr int64_t MAX_DIM_SIZE = 8;
static constexpr int64_t HALF_MAX_DIM_SIZE = (MAX_DIM_SIZE+1)/2;

static constexpr int SIZE_OF_HALF = 2;

// 小块大小范围（字节）
static constexpr int SMALL_BLOCK_SIZE_LOWER = 256;
static constexpr int SMALL_BLOCK_SIZE_UPPER = 512;
static constexpr int SMALL_BLOCK_LEN_UPPER = SMALL_BLOCK_SIZE_UPPER/SIZE_OF_HALF;

// 每个小块中A轴坐标数量上限
static constexpr int SMALL_BLOCK_A_COORDS_UPPER = SMALL_BLOCK_SIZE_UPPER/SIZE_OF_HALF;

struct PhysicalAddressBlock {
    uint64_t begin;
    uint64_t len;
};

struct ARPos {
    uint64_t A;
    uint64_t R;
};

struct ARBlock {
    ARPos pos, length;
};

struct Method1Block {
    uint64_t roundA;
    uint64_t roundR;
    int32_t blockIdx;
    int32_t snA; //<当前轮计算的A数量
    int32_t snR; //<当前轮当前核心计算的R数量
};

struct QAxis {
    int8_t dimCount;
    int64_t stride[HALF_MAX_DIM_SIZE]; //stride[0]是stride[d]*s
    int64_t len[HALF_MAX_DIM_SIZE]; //len[0]是 floor(d/s)
};
struct AQAxis : public QAxis {
    int64_t out_stride[HALF_MAX_DIM_SIZE]; //stride[0]是stride[d]*s
};

struct ARsFAxis {
    AQAxis A_QAxis;
    QAxis R_QAxis;

    // 完整小块、不完整小块
    int sf[2];
    int sf_AlignedToVectorW;
    int sfa[2];
    int sfa_AlignedToVectorW;

    int32_t f;

    int32_t e, s, es;

    uint64_t mask[SMALL_BLOCK_A_COORDS_UPPER][2][2];

    bool isAIncomplete;
    bool isRIncomplete;
};

struct Method1BlockAxis {
    int64_t nBigARounds;
    int64_t nBigRRounds;
    int64_t nBigCores;

    // [小轮次A，大轮次A增量]
    int64_t ACountForRound[2];
    int64_t ACountForBigRoundAlignedToVectorW;

    // 小R轮次：[小核snR, 大核snR增量] R可能过小，导致一些核心没有任务
    // 大R轮次：[小核snR, 大核snR增量]
    int64_t RCountForCore[2][2];

    inline int64_t get_s_nA(const Method1Block &block) const {
        return ACountForRound[0] + (block.roundA < static_cast<uint64_t>(nBigARounds) ? ACountForRound[1]:0);
    }
    inline int64_t get_s_nR(const Method1Block &block) const {
        const int kSmall = 0, kBig=1;
        int isBigRRound = block.roundR < static_cast<uint64_t>(nBigRRounds) ? kBig: kSmall;

        int64_t smallRRoundCount = RCountForCore[isBigRRound][0];
        int64_t bigRRoundCount = smallRRoundCount + RCountForCore[isBigRRound][1];

        return block.blockIdx < nBigCores ? smallRRoundCount: bigRRoundCount;
    }

};


#endif