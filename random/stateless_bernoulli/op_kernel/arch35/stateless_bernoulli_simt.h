/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file stateless_bernoulli_simt.h
 * \brief
 */

#ifndef STATELESS_BERNOULLI_H
#define STATELESS_BERNOULLI_H

#include <cmath>
#include <limits.h>
#include "../common/op_kernel/math_util.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "random_kernel_base.h"

namespace StatelessBernoulli {
using namespace AscendC;

constexpr uint32_t PHILOX_THREAD_LAUNCH = 1024;
constexpr uint32_t PHILOX_BLOCK_THREAD = 256;
constexpr uint32_t MAX_BLOCK_NUMS = 624;
constexpr int32_t STEP = 4;

template <typename Tp, typename To>
__simt_vf__ __aicore__ LAUNCH_BOUND(PHILOX_THREAD_LAUNCH) inline void PhiloxInt32(
__gm__ To* outGm, __gm__ Tp* probGm, const StatelessBernoulliTilingData *__restrict tilingData,  uint32_t magic, uint32_t totalThreads)
{
    uint32_t counter[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
    uint32_t key[ALG_KEY_SIZE] = {0, 0};
    PhiloxAlgParsInit(key, counter, tilingData->seed, tilingData->offset);

    if (isProbScalar == 1) {
        for (int32_t i = (Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx()) * STEP; i < tilingData->outputLength; 
        i += Simt::GetBlockNum() * Simt::GetThreadNum() * STEP)
        {
            float results[ALG_KEY_SIZE] = {0, 0, 0, 0};
            ThreadMappingAndSkip<Step, 0>(i, counter, matic, shift, totalThreads);
            PhiloxRandomSimt(key, counter, results);
            for (uint8_t j = 0; j < 4; ++j) {
                outGm[i+j] = results[j] <= probGm[0] ? 1 : 0;
            }
        }
    }else {
        for (int32_t i = (Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx()) * STEP; i < tilingData->outputLength; 
        i += Simt::GetBlockNum() * Simt::GetThreadNum() * STEP)
        {
            float results[ALG_KEY_SIZE] = {0, 0, 0, 0};
            PhiloxRandomSimt(key, counter, results);
            for (uint8_t j = 0; j < 4; ++j) {
                outGm[i+j] = results[j] <= probGm[i+j] ? 1 : 0;
            }
        }
    }
}

template <typename Tp, typename To>
__simt_vf__ __aicore__ LAUNCH_BOUND(PHILOX_THREAD_LAUNCH) inline void PhiloxInt64(
__gm__ To* outGm, __gm__ Tp* probGm, const StatelessBernoulliTilingData *__restrict tilingData,  uint32_t magic, uint32_t totalThreads)
{
    uint32_t counter[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
    uint32_t key[ALG_KEY_SIZE] = {0, 0};
    PhiloxAlgParsInit(key, counter, tilingData->seed, tilingData->offset);

    if (isProbScalar == 1) {
        for (int32_t i = (Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx()) * STEP; i < tilingData->outputLength; 
        i += Simt::GetBlockNum() * Simt::GetThreadNum() * STEP)
        {
            float results[ALG_KEY_SIZE] = {0, 0, 0, 0};
            ThreadMappingAndSkip<Step, 0>(i, counter, matic, shift, totalThreads);
            PhiloxRandomSimt(key, counter, results);
            for (uint8_t j = 0; j < 4; ++j) {
                outGm[i+j] = results[j] <= probGm[0] ? 1 : 0;
            }
        }
    }else {
        for (int32_t i = (Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx()) * STEP; i < tilingData->outputLength; 
        i += Simt::GetBlockNum() * Simt::GetThreadNum() * STEP)
        {
            float results[ALG_KEY_SIZE] = {0, 0, 0, 0};
            PhiloxRandomSimt(key, counter, results);
            for (uint8_t j = 0; j < 4; ++j) {
                outGm[i+j] = results[j] <= probGm[i+j] ? 1 : 0;
            }
        }
    }
}

template <typename Tp, typename To>
__aicore__ inline void StatelessBernoulli::Init(){}

template <typename Tp, typename To>
__aicore__ inline void Process(GM_ADDR prob, GM_ADDR out, const StatelessBernoulliTilingData *__restrict tilingData)
{
    if (GetBlockIdx() >= tilingData -> blockNum) return;

    //todo outLength是否越界
    uint32_t  minBlockNums = (tilingData -> outputLength + PHILOX_THREAD_LAUNCH - 1) / PHILOX_THREAD_LAUNCH;
    minBlockNums = minBlockNums < MAX_BLOCK_NUMS ? gridx : MAX_BLOCK_NUMS;
    uint32_t totalThreads = minBlockNums * PHILOX_BLOCK_THREAD;
    uint32_t magic = 0;
    uint32_t shift = 0;
    GetUnintDivMagicAndShift(magic, shift, totalThreads);
    AscendC::Simt::VF_CALL<PhiloxInt32<To, Tp>>(AscendC::Simt::Dim3(PHILOX_THREAD_LAUNCH), 
        (__gm__ To*)(prob.GetPhyAddr()), (__gm__ To*)(probGm_.GetPhyAddr()), tilingData, magic, shift, totalThreads);
}


template <typename Tp, typename To>
class StatelessBernoulli{

public:
    __aicore__ inline StatelessBernoulli(){};
    __aicore__ inline void Init(GM_ADDR shape, GM_ADDR prob, GM_ADDR out, GM_ADDR workspace, const StatelessBernoulliTilingData *__restrict tilingData, AscendC::TPipe *pipeIn);
    __aicore__ inline void Process(GM_ADDR prob, GM_ADDR out, const StatelessBernoulliTilingData *__restrict tilingData);
}; // class StatelessBernoulli
} // namespace StatelessBernoulli

#endif // STATELESS_BERNOULLI_H