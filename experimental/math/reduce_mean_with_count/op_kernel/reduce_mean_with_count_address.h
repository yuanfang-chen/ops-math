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

// 小块大小范围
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
    int32_t sn_A; //<当前核心计算的A数量
    int32_t sn_R; //<当前核心计算的R数量
};

struct QAxis {
    int8_t dimCount;
    int64_t stride[HALF_MAX_DIM_SIZE]; //stride[0]是stride[d]*s
    int64_t len[HALF_MAX_DIM_SIZE]; //len[0]是 floor(d/s)

    int64_t totalQ;
};

struct ARsFAxis {
    QAxis A_QAxis;
    QAxis R_QAxis;

    // 完整小块、不完整小块
    int sf[2];
    int sf_AlignedToVectorW;
    int fa[2];
    int fa_AlignedToVectorW;
    int sfa;
    int ssfa;

    int32_t F, fa;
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

    // 非最后一轮R都是大轮次，最后一轮可能不是
    int64_t RCountForCompleteRound;
    // R可能过小，导致一些核心没有
    int64_t RCountForInCompleteRound;

    int64_t ARounds, RRounds;
    inline int64_t get_s_nA(const Method1Block &block) const {
        return ACountForRound[0] + (block.roundA < nBigARounds ? ACountForRound[1]:0);
    }
    inline int64_t get_s_nR(const Method1Block &block) const {
        int isBigRRound = block.roundR < nBigRRounds;
        int64_t smallRRoundCount = RCountForCore[isBigARound][0];
        int64_t bigRRoundCount = smallRRoundCount + RCountForCore[isBigARound][1];

        return RCountForCore[0] + (block.blockIdx < nBigCores ? smallRRoundCount:bigRRoundCount);
    }

};


#endif