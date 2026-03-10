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
#include "pad_v3_grad_struct.h"

constexpr int32_t THREAD_DIM = 2048;
constexpr int8_t CONST3 = 3;

// template <typename T>
// constexpr bool is_fp8_fp16_bfp32()
// {
//     // return std::is_same_v<T, float8_t> || std::is_same_v<T, float16_t> || std::is_same_v<T, bfloat16_t>;
//     return std::is_same_v<T, float16_t> || std::is_same_v<T, bfloat16_t>;
// }

namespace PadV3Grad {
using namespace AscendC;

template <typename T>
class PadV3GradCircularSimt {
public:
    __aicore__ inline PadV3GradCircularSimt(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const PadV3GradACTilingData* tilingData);
    __aicore__ inline void Process(GM_ADDR tiling);

private:
    GlobalTensor<T> mInputGM_;
    GlobalTensor<T> mOutputGM_;
    uint32_t mBlockIdx_;               // 核号
    const PadV3GradACTilingData* mTD_; // tilingData
};

template <typename T>
__aicore__ inline void PadV3GradCircularSimt<T>::Init(GM_ADDR x, GM_ADDR y, const PadV3GradACTilingData* tilingData)
{
    mBlockIdx_ = GetBlockIdx();
    mTD_ = tilingData;

    mInputGM_.SetGlobalBuffer((__gm__ T*)x);
    mOutputGM_.SetGlobalBuffer((__gm__ T*)y);
}

template <typename T, uint8_t DIM_NUM>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeCircular(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint64_t outputSize, uint32_t blockIdx,
    uint32_t blockNum)
{
    struct IdxAndTimes {
        uint64_t inGmIdx[CONST3]{0};
        uint8_t cnt = 1;
    };
    GET_TILING_DATA_PTR_WITH_STRUCT(PadV3GradACTilingData, mTD, tiling);

    // using CastType_ = std::conditional_t<is_fp8_fp16_bfp32<T>(), float32_t, T>;

    for (uint64_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {

        int32_t outIndex[DIM_NUM]{0};
        int32_t inIndex[DIM_NUM]{0};
        uint64_t yIdx = idx;

        // 计算输出索引
        for (uint8_t i = 0; i < mTD->dimNum - 1; i++) {
            outIndex[i] = yIdx / mTD->outStride[i];
            yIdx = yIdx % mTD->outStride[i];
        }
        outIndex[mTD->dimNum - 1] = yIdx;

        // 当前输出位置再输入的索引
        for (uint8_t i = 0; i < mTD->dimNum; i++) {
            inIndex[i] = outIndex[i] + mTD->leftPad[i];
        }

        // 判断当前输入位置是否被裁剪
        bool isCut = false;
        for (uint8_t i = 0; i < mTD->dimNum; i++) {
            if (inIndex[i] < 0 || inIndex[i] >= mTD->inShape[i]) {
                isCut = true;
                break;
            }
        }
        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes inIdxCnt[DIM_NUM];
        if (isCut) {
            outputGM[idx] = 0;
        } else {
            for (uint8_t i = 0; i < mTD->dimNum; i++) {
                inIdxCnt[i].inGmIdx[0] = inIndex[i] * mTD->inStride[i];
                // 判断是否填充到左边
                if (outIndex[i] >= mTD->outShape[i] - mTD->leftPad[i]) {
                    inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (inIndex[i] - mTD->outShape[i]) * mTD->inStride[i];
                    inIdxCnt[i].cnt++;
                }
                // 判断是否填充到右边
                if (outIndex[i] < mTD->rightPad[i]) {
                    inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (inIndex[i] + mTD->outShape[i]) * mTD->inStride[i];
                    inIdxCnt[i].cnt++;
                }
            }

            T total = 0;
            // fp8 fp16 bf16 类型转换
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
                uint64_t a0Offset = inIdxCnt[0].inGmIdx[a0];
                for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; a1++) {
                    uint64_t a1Offset = a0Offset + inIdxCnt[1].inGmIdx[a1];
                    total += inputGM[a1Offset];
                }
            }
            outputGM[idx] = total;
        }
    }
}

// template <typename T>
// __simt_callee__  __aicore__ void pros(T to){
// }

template <typename T>
__aicore__ inline void PadV3GradCircularSimt<T>::Process(GM_ADDR tiling)
{
    uint32_t blockNum = GetBlockNum(); // 获取到核数
    if (mBlockIdx_ >= blockNum) {
        return;
    }

    uint64_t outputSize = 1;
    for (uint8_t i = 0; i < mTD_->dimNum; i++) {
        outputSize *= mTD_->outShape[i];
    }

    if (outputSize == 0) {
        return;
    }
    // const uint8_t DIM = mTD_->dimNum;
    Simt::VF_CALL<SimtComputeCircular<T, 2>>(
        Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
        tiling, outputSize, mBlockIdx_, blockNum);
}

} // namespace PadV3Grad
#endif
