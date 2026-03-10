/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pad_v3_circular_simt.h
 * \brief pad_v3_circular_simt
 */

#ifndef PAD_V3_CIRCULAR_SIMT_H
#define PAD_V3_CIRCULAR_SIMT_H

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "pad_v3_tilingdata.h"

constexpr int32_t THREAD_DIM = 2048;
constexpr int8_t CONST3 = 3;
namespace PadV3Grad {
using namespace AscendC;

template <typename T>
class PadV3GradCircularSimt {
public:
    __aicore__ inline PadV3GradCircularSimt(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    GlobalTensor<T> mInputGM_;
    GlobalTensor<T> mOutputGM_;
    uint32_t mBlockIdx_;             // 核号
    const PadV3GradTilingData* mTD_; // tilingData
};

template <typename T>
__aicore__ inline void PadV3GradCircularSimt<T>::Init(GM_ADDR x, GM_ADDR y, const PadV3GradTilingData* tilingData)
{
    mBlockIdx_ = GetBlockIdx();
    mTD_ = tilingData;

    mInputGM_.SetGlobalBuffer((__gm__ T*)x);
    mOutputGM_.SetGlobalBuffer((__gm__ T*)y);
}

template <typename T>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__
    void SimtComputeCircular(__gm__ T* inputGM, __gm__ volatile T* outputGM, int32 dim, GM_ADDR tiling)
{
    struct IdxAndTimes {
        uint64_t inGmIdx[CONST3]{0};
        uint8_t cnt = 1;
    };
    GET_TILING_DATA_PTR_WITH_STRUCT(PadV3GradTilingData, mTD, tiling);

    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int32_t outIndex[dim]{0};
        int32_t inIndex[dim]{0};
        uint32_t yIdx = idx;

        // 计算输出索引
        for (int i = 0; i < dim - 1; i++) {
            outIndex[i] = yIdx / mTD->outStride[i];
            yIdx = yIdx % mTD->outStride[i];
        }
        outIndex[dim - 1] = yIdx;

        // 当前输出位置再输入的索引
        for (int i = 0; i < dim; i++) {
            inIndex[i] = outIndex[i] + mTD->leftPad[i];
        }

        // 判断当前输入位置是否被裁剪
        bool isCut = false;
        for (int i = 0; i < dim; i++) {
            if (inIndex[i] < 0 || inIndex[i] >= mTD->inShape[i]) {
                isCut = true;
                break;
            }
        }
        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes inIdxCnt[dim];
        if (isCut) {
            outputGm[idx] = 0;
        } else {
            for (uint8_t i = 0; i < dim; i++) {
                inIdxCnt[i].inGmIdx[0] = inIndex[i] * mTD->inStride[i];
                // 判断是否填充到左边
                if (outIndex[i] >= outShape[i] - mTD->leftPad[i]) {
                    inIdxCnt[i].cnt++;
                    inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (inIndex[i] - mTD->outShape[i]) * mTD->inStride[i];
                }
                // 判断是否填充到右边
                if (outIndex[i] < rightPad[i]) {
                    inIdxCnt[i].cnt++;
                    inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (inIndex[i] + mTD->outShape[i]) * mTD->inStride[i];
                }
            }
            T total = 0;
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
                uint64_t a0Offset = inIdxCnt[0].inGmIdx[a0];
                for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; a1++) {
                    uint64_t a1Offset = a0Offset + inIdxCnt[1].inGmIdx[a1];
                    total += inputGm[a1Offset];
                }
            }
            outputGm[idx] = total;
        }
    }
}

// template <typename T>
// __simt_callee__  __aicore__ void pros(){
// }

template <typename T>
__aicore__ inline void PadV3GradCircularSimt<T>::Process(GM_ADDR tiling)
{
    uint32_t blockNum = GetBlockNum(); // 获取到核数
    if (mBlockIdx_ >= blockNum) {
        return;
    }

    if (outputSize == 0) {
        return;
    }

    Simt::VF_CALL<SimtComputeCircular<T>>(
        Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
        tiling);
}

} // namespace PadV3Grad
#endif
