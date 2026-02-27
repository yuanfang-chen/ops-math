/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file stateless_bernoulli_simt.h
 * \brief
 */

#ifndef STATELESS_BERNOULLI_H
#define STATELESS_BERNOULLI_H

#include <cmath>
#include <limits.h>
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "../../random_common/arch35/random_kernel_base.h"

namespace StatelessBernoulli {
using namespace AscendC;
using namespace RandomKernelBase;

constexpr uint32_t PHILOX_THREAD_LAUNCH = 1024;
constexpr uint32_t MAX_THREADS_PER_PROCESSOR = 2048;
constexpr uint32_t PHILOX_BLOCK_THREAD = 512;
constexpr uint32_t MAX_BLOCK_NUMS = 2147483647;
constexpr int32_t STEP = 4;

template <typename Tp, typename To>
__simt_vf__ __aicore__ LAUNCH_BOUND(PHILOX_THREAD_LAUNCH) inline void PhiloxInt32(
    __gm__ To* outGm, __gm__ Tp* probGm, int64_t offset, int64_t seed, int64_t outputSize, int64_t isProbScalar,
    uint32_t magic, uint32_t shift, uint32_t totalThreads)
{
    uint32_t counterTmp[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
    uint32_t key[ALG_KEY_SIZE] = {0, 0};
    PhiloxAlgParsInit(key, counterTmp, seed, offset);

    if (isProbScalar == 1) {
        float probFp32 = 0.0f;
        if constexpr (!AscendC::IsSameType<Tp, float>::value) {
            probFp32 = static_cast<float>(probGm[0]);
        } else {
            probFp32 = probGm[0];
        }

        for (int32_t i = (Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx()) * STEP; i < outputSize;
             i += Simt::GetBlockNum() * Simt::GetThreadNum() * STEP) {
            uint32_t counter[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
            CopyArray<ALG_COUNTER_SIZE>(counter, counterTmp);
            float results[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
            ThreadMappingAndSkip<STEP, 0>(i, counter, magic, shift, totalThreads);
            PhiloxRandomSimt(key, counter, results);
            for (uint8_t j = 0; j < 4; ++j) {
                if (i + j >= outputSize) {
                    break;
                }
                outGm[i + j] = results[j] <= probFp32 ? 1 : 0;
            }
        }
    } else {
        for (int32_t i = (Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx()) * STEP; i < outputSize;
             i += Simt::GetBlockNum() * Simt::GetThreadNum() * STEP) {
            uint32_t counter[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
            CopyArray<ALG_COUNTER_SIZE>(counter, counterTmp);
            float results[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
            ThreadMappingAndSkip<STEP, 0>(i, counter, magic, shift, totalThreads);
            PhiloxRandomSimt(key, counter, results);
            for (uint8_t j = 0; j < 4; ++j) {
                if (i + j >= outputSize) {
                    break;
                }

                float probFp32 = 0.0f;
                if constexpr (!AscendC::IsSameType<Tp, float>::value) {
                    probFp32 = static_cast<float>(probGm[i + j]);
                } else {
                    probFp32 = probGm[i + j];
                }
                outGm[i + j] = results[j] <= probFp32 ? 1 : 0;
            }
        }
    }
}

template <typename Tp, typename To>
__simt_vf__ __aicore__ LAUNCH_BOUND(PHILOX_THREAD_LAUNCH) inline void PhiloxInt64(
    __gm__ To* outGm, __gm__ Tp* probGm, int64_t offset, int64_t seed, int64_t outputSize, int64_t isProbScalar,
    uint32_t magic, uint32_t shift, uint32_t totalThreads)
{
    uint32_t counterTmp[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
    uint32_t key[ALG_KEY_SIZE] = {0, 0};
    PhiloxAlgParsInit(key, counterTmp, seed, offset);

    if (isProbScalar == 1) {
        float probFp32 = 0.0f;
        if constexpr (!AscendC::IsSameType<Tp, float>::value) {
            probFp32 = static_cast<float>(probGm[0]);
        } else {
            probFp32 = probGm[0];
        }

        for (int64_t i = (Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx()) * STEP; i < outputSize;
             i += Simt::GetBlockNum() * Simt::GetThreadNum() * STEP) {
            uint32_t counter[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
            CopyArray<ALG_COUNTER_SIZE>(counter, counterTmp);
            float results[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
            ThreadMappingAndSkip<STEP, 0>(i, counter, magic, shift, totalThreads);
            PhiloxRandomSimt(key, counter, results);
            for (uint8_t j = 0; j < 4; ++j) {
                if (i + j >= outputSize) {
                    break;
                }
                outGm[i + j] = results[j] <= probFp32 ? 1 : 0;
            }
        }
    } else {
        for (int64_t i = (Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx()) * STEP; i < outputSize;
             i += Simt::GetBlockNum() * Simt::GetThreadNum() * STEP) {
            uint32_t counter[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
            CopyArray<ALG_COUNTER_SIZE>(counter, counterTmp);
            float results[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
            PhiloxRandomSimt(key, counter, results);
            for (uint8_t j = 0; j < 4; ++j) {
                if (i + j >= outputSize) {
                    break;
                }

                float probFp32 = 0.0f;
                if constexpr (!AscendC::IsSameType<Tp, float>::value) {
                    probFp32 = static_cast<float>(probGm[i + j]);
                } else {
                    probFp32 = probGm[i + j];
                }
                outGm[i + j] = results[j] <= probFp32 ? 1 : 0;
            }
        }
    }
}

template <typename Tp, typename To>
class StatelessBernoulliKernel {
public:
    __aicore__ inline StatelessBernoulliKernel(){};
    __aicore__ inline void Process(
        GM_ADDR prob, GM_ADDR out, const StatelessBernoulliTilingData* __restrict tilingData);
}; // class StatelessBernoulliKernel

template <typename Tp, typename To>
__aicore__ inline void StatelessBernoulliKernel<Tp, To>::Process(
    GM_ADDR prob, GM_ADDR out, const StatelessBernoulliTilingData* __restrict tilingData)
{
    if (GetBlockIdx() >= tilingData->blockNum)
        return;

    // todo outLength是否越界
    uint32_t minBlockNums = (tilingData->outputSize + MAX_THREADS_PER_PROCESSOR - 1) / MAX_THREADS_PER_PROCESSOR;
    minBlockNums = minBlockNums < MAX_BLOCK_NUMS ? minBlockNums : MAX_BLOCK_NUMS;
    uint32_t totalThreads = minBlockNums * PHILOX_BLOCK_THREAD;
    uint32_t magic = 0;
    uint32_t shift = 0;
    GetUintDivMagicAndShift(magic, shift, totalThreads);

    if (tilingData->outputSize <= INT32_MAX) {
        AscendC::Simt::VF_CALL<PhiloxInt32<Tp, To>>(
            AscendC::Simt::Dim3(PHILOX_THREAD_LAUNCH), (__gm__ To*)out, (__gm__ Tp*)prob, tilingData->philoxOffset,
            tilingData->seed, tilingData->outputSize, tilingData->isProbScalar, magic, shift, totalThreads);
    } else {
        AscendC::Simt::VF_CALL<PhiloxInt64<Tp, To>>(
            AscendC::Simt::Dim3(PHILOX_THREAD_LAUNCH), (__gm__ To*)out, (__gm__ Tp*)prob, tilingData->philoxOffset,
            tilingData->seed, tilingData->outputSize, tilingData->isProbScalar, magic, shift, totalThreads);
    }
}

} // namespace StatelessBernoulli

#endif // STATELESS_BERNOULLI_H