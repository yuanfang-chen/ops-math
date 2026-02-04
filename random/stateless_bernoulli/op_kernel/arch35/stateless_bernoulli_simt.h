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
 * \file stateless_bernoulli.h
 * \brief
 */

#ifndef STATELESS_BERNOULLI_H
#define STATELESS_BERNOULLI_H

#include <cmath>
#include <limits.h>
#include "../common/op_kernel/math_util.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "stateless_bernoulli_sort.h"
#include "stateless_bernoulli_random.h"
#include "stateless_bernoulli_struct.h"

namespace StatelessBernoulli {
using namespace AscendC;

template <typename Y, typename N>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_LAUNCH) inline void CopyData(
    __gm__ volatile Y* outGm_, __gm__ N* randWorkSpace_, int64_t n,
    uint32_t factor, uint32_t repeatTimes)
{
    for (uint16_t i = 0; i < repeatTimes; i++) {
        uint64_t blockIdx = Simt::GetBlockIdx() * factor + i;
        uint64_t tid = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx();
        if (tid > n - 1) return; // out of range
        outGm_[tid] = static_cast<Y>(randWorkSpace_[tid]);
    }   
}

template <typename R>
__simt_vf__ __aicore__ LAUNCH_BOUND(PHILOX_THREAD_LAUNCH) inline void PhiloxInt32(
__gm__ volatile R* randWorkSpace, int32_t n, int32_t randomBits,
uint32_t factor, uint32_t repeatTimes, uint32_t coreNum, int32_t offset,
uint32_t key0, uint32_t key1)
{
    if (Simt::GetBlockIdx() >= coreNum) return;
    uint32_t counter[ALG_COUNTER_SIZE] = {0};
    uint32_t key[ALG_KEY_SIZE] = {key0, key1};
    uint32_t results[ALG_COUNTER_SIZE];
    uint32_t last[ALG_COUNTER_SIZE];
    int32_t torch[TORCH_COUNTER_SIZE];
    int32_t mask = static_cast<int32_t>((1UL << randomBits) - 1);
    uint32_t state = 0;
    uint32_t gridx = (n + 256 -1) / 256;
    gridx = Simt::Min(gridx, static_cast<uint32_t>(864)); 
    int32_t rounded_size = ((n - 1) / (256 * gridx * 2) + 1) * (256 * gridx * 2);
    for (uint16_t i = 0; i < repeatTimes; i++) {
        uint32_t blockIdx = Simt::GetBlockIdx() * factor + i;
        uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx();
        RandInit(state, idx, offset, key, counter, last);
        for(int32_t linear_index = idx; linear_index < rounded_size; linear_index += (256 * gridx * 2)) {
            Rand4(state, key, counter, results, last);
            ConvertToTorch<int32_t>(torch, results); 
            for (uint32_t ii = 0; ii < 2; ii++) {
                uint32_t li = linear_index + 256 * gridx * ii;
                if (li < n) {
                    randWorkSpace[li] = crandUniform4(static_cast<R>(torch[ii] & mask), probGm_[li]);
                }
            }
        }
    }
}

template <typename R>
__simt_vf__ __aicore__ LAUNCH_BOUND(PHILOX_THREAD_LAUNCH) inline void PhiloxInt64(
__gm__ volatile R* randWorkSpace, int64_t n, int32_t randomBits,
uint32_t factor, uint32_t repeatTimes, uint32_t coreNum, int64_t offset,
uint32_t key0, uint32_t key1)
{
    if (Simt::GetBlockIdx() >= coreNum) return;
    uint32_t counter[ALG_COUNTER_SIZE] = {0};
    uint32_t key[ALG_KEY_SIZE] = {key0, key1};
    uint32_t results[ALG_COUNTER_SIZE];
    uint32_t last[ALG_COUNTER_SIZE];
    int64_t torch[TORCH_COUNTER_SIZE];
    int64_t mask = static_cast<int64_t>((1UL << randomBits) - 1);
    uint32_t state = 0;
    uint64_t gridx = (n + 256 -1) / 256;
    gridx = Simt::Min(gridx, static_cast<uint64_t>(864)); 
    int64_t rounded_size = ((n - 1) / (256 * gridx * 2) + 1) * (256 * gridx * 2);
    for (uint16_t i = 0; i < repeatTimes; i++) {
        uint64_t blockIdx = Simt::GetBlockIdx() * factor + i;
        uint64_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx();
        RandInit(state, idx, offset, key, counter, last);
        for(int64_t linear_index = idx; linear_index < rounded_size; linear_index += (256 * gridx * 2)) {
            Rand4(state, key, counter, results, last);
            ConvertToTorch<int64_t>(torch, results); 
            for (uint64_t ii = 0; ii < 2; ii++) {
                uint64_t li = linear_index + 256 * gridx * ii;
                if (li < n) {
                    randWorkSpace[li] = torch[ii] & mask;
                }
            }
        }
    }
}

template <typename Tn, typename Tr, typename Ty>
class StatelessBernoulli{

public:
    __aicore__ inline StatelessBernoulli(TPipe* pipe, const StatelessBernoulliTilingData* __restrict tiling) : pipe_(pipe), tilingData_(tiling)
    {};
    __aicore__ inline void Init(GM_ADDR shape, GM_ADDR prob, GM_ADDR y, GM_ADDR workspace)
    {
        InitParams();

        auto blockIdx = GetBlockIdx();

        probGm_.SetGlobalBuffer((__gm__ Ty *)(prob));
        outGm_.SetGlobalBuffer((__gm__ Ty *)(y));

        usrWorkspace = AscendC::GetUserWorkspace(workspace);

        uint64_t wkOffsetBits = 0;
        wkOffsetBits = wkOffsetBits + static_cast<uint64_t>(n_ * sizeof(Tn));
        randWorkSpace_.SetGlobalBuffer((__gm__ Tr *)(usrWorkspace + wkOffsetBits), n_);
    }

    __aicore__ inline void InitParams()
    {
        randomBits_ = tilingData_->randomBits;
        realCoreNum_ = GetBlockNum();
        factor_ = tilingData_->islandFactor;              // 每个AiCore的线程循环次数
        factorTail_ = tilingData_->islandFactorTail;      // 最后一个AiCore的线程循环次数
        randomWkSizeByte_ = tilingData_->randomWkSizeByte;
        subNTileCount_ = tilingData_->subNTileCount;

        n_ = static_cast<int64_t>(tilingData_->outputSize_);
        offset_ = tilingData_->philoxOffset;

        uint32_t gridx = static_cast<uint32_t>((n_ + 256 - 1) / 256);
        uint32_t cudaThreadBlockCount = gridx > 864 ? 864 : gridx;
        philoxFactor_ = Ops::Base::CeilDiv(static_cast<uint32_t>(cudaThreadBlockCount), static_cast<uint32_t>(realCoreNum_));
        philoxNeedCoreNum_ = Ops::Base::CeilDiv(static_cast<uint32_t>(cudaThreadBlockCount), static_cast<uint32_t>(philoxFactor_));
        philoxFactorTail_ = cudaThreadBlockCount - philoxFactor_ * (philoxNeedCoreNum_ - 1);
        if (GetBlockIdx() == philoxNeedCoreNum_-1) {
            philoxRepeatTimes = philoxFactorTail_;
        } else {
            philoxRepeatTimes = philoxFactor_;
        }

        uint32_t cudaFisherThreadBlockCount = static_cast<uint32_t>((n_ + 511) / 512);
        fisherNeedCoreNum_ = Ops::Base::CeilDiv(cudaFisherThreadBlockCount, factor_);
        if (GetBlockIdx() == fisherNeedCoreNum_ - 1) {
            repeatTimes = factorTail_;
        } else {
            repeatTimes = factor_;
        }

        for (uint32_t i = 0; i < ALG_KEY_SIZE; i++) {
            key_[i] = tilingData_->philoxKey[i];
        }
        for (uint32_t i = 0; i < SUB_N_TILE_COUNT; i++) {
            subNTile_[i] = tilingData_->subNTile[i];
        }
    }

    __aicore__ inline void Process()
    {
        randomProcess(n_, offset_);

        // Sort
        pipe_->Reset();

        SyncAll(); 
        AscendC::Simt::VF_CALL<CopyData<Ty, Tn>>(AscendC::Simt::Dim3{USED_THREAD},
                        (__gm__ Ty*)(outGm_.GetPhyAddr()), (__gm__ Tn*)(randWorkSpace_.GetPhyAddr()), n_,
                        factor_, repeatTimes);
        SyncAll();
    }


private:

    __aicore__ inline bool canUse32bitIndexing(int64_t curN)
    {
        int64_t maxVal = std::numeric_limits<int32_t>::max();
        if (curN > maxVal) {
            return false;
        }
        int64_t maxOffset = 1 + (curN - 1) * sizeof(Tr);
        if (maxOffset > maxVal) {
            return false;
        }
        return true;
    }

    __aicore__ inline uint64_t calcCounterOffset(int64_t currentN)
    {
        uint32_t gridx = static_cast<uint32_t>((currentN + 256 - 1) / 256);
        uint32_t cudaThreadBlockCount = gridx > 864 ? 864 : gridx;
        uint64_t counterOffset = (currentN / (256 * cudaThreadBlockCount * 2) + 1) * 4;
        return counterOffset;
    }

    __aicore__ inline void randomProcess(int64_t curN, uint64_t curOffset)
    {
        uint64_t counterOffsetList[SUB_N_TILE_COUNT] = {curOffset};

        if (subNTileCount_ > 1) {
            counterOffsetList[0] = calcCounterOffset(curN) + curOffset;
        }

        uint64_t currentLow;
        uint64_t currentCounterOffset;
        for (int i = 0; i < subNTileCount_; i++) {
            int64_t currentN = subNTile_[i];
            if (i == 0) {
                currentLow = 0;
                currentCounterOffset = counterOffsetList[i];
            } else {
                currentLow = currentLow + subNTile_[i - 1];
                counterOffsetList[i] = counterOffsetList[i - 1] + calcCounterOffset(currentN);
                currentCounterOffset = counterOffsetList[i];
            }

            // 计算needCore
            uint32_t gridx = static_cast<uint32_t>((currentN + 256 - 1) / 256);
            uint32_t cudaThreadBlockCount = gridx > 864 ? 864 : gridx;
            philoxFactor_ = Ops::Base::CeilDiv(static_cast<uint32_t>(cudaThreadBlockCount), static_cast<uint32_t>(realCoreNum_));
            philoxNeedCoreNum_ = Ops::Base::CeilDiv(static_cast<uint32_t>(cudaThreadBlockCount), static_cast<uint32_t>(philoxFactor_));
            philoxFactorTail_ = cudaThreadBlockCount - philoxFactor_ * (philoxNeedCoreNum_ - 1);
            if (GetBlockIdx() == philoxNeedCoreNum_-1) {
                philoxRepeatTimes = philoxFactorTail_;
            } else {
                philoxRepeatTimes = philoxFactor_;
            }              

            if (randomBits_ <= 32) {
                AscendC::Simt::VF_CALL<PhiloxInt32<Tr>>(AscendC::Simt::Dim3(PHILOX_USED_THREAD),
                    (__gm__ Tr*)(randWorkSpace_[currentLow].GetPhyAddr()), static_cast<int32_t>(currentN), randomBits_,
                    philoxFactor_, philoxRepeatTimes, philoxNeedCoreNum_, currentCounterOffset, 
                    key_[0], key_[1]);
            } else {
                AscendC::Simt::VF_CALL<PhiloxInt64<Tr>>(AscendC::Simt::Dim3(PHILOX_USED_THREAD),
                    (__gm__ Tr*)(randWorkSpace_[currentLow].GetPhyAddr()), currentN, randomBits_,
                    philoxFactor_, philoxRepeatTimes, philoxNeedCoreNum_, currentCounterOffset, 
                    key_[0], key_[1]);
            }

            SyncAll();
        }

        counterOffset_ = counterOffsetList[subNTileCount_ - 1] + calcCounterOffset(subNTile_[subNTileCount_ - 1]);
    }

private:
    GlobalTensor<Tr> randWorkSpace_;
    GlobalTensor<Tr> proGm_;
    GlobalTensor<Ty> outGm_;

private:
    TPipe* pipe_;

private:
    const StatelessBernoulliTilingData* tilingData_;
    int32_t randomBits_;
    uint32_t realCoreNum_;
    uint32_t philoxNeedCoreNum_;
    uint32_t fisherNeedCoreNum_;
    uint32_t philoxWkOffset_ = 0;
    uint32_t key_[ALG_KEY_SIZE] = {0};
    int16_t subNTileCount_;
    int32_t subNTile_[SUB_N_TILE_COUNT];
    uint32_t factor_;
    uint32_t philoxFactor_;
    uint32_t philoxFactorTail_;
    uint32_t factorTail_;
    uint32_t repeatTimes;
    uint32_t philoxRepeatTimes;
    uint64_t randomWkSizeByte_;

    uint32_t nCount; // 当前核需要生成的n的长度
    int64_t n_; // n
    int64_t seed_; // seed
    int64_t offset_; // offset
    int64_t counterOffset_ = 0;

    GM_ADDR usrWorkspace;
}; // class StatelessBernoulli
} // namespace StatelessBernoulli

#endif // STATELESS_BERNOULLI_H