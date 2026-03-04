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
 * \file hard_swish_v2.h
 * \brief HardSwishV2算子Kernel实现
 */
#ifndef HARD_SWISH_V2_H
#define HARD_SWISH_V2_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "hard_swish_v2_tiling_data.h"
#include "hard_swish_v2_tiling_key.h"

namespace HardSwishV2Op {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr float NEG_THREE = -3.0f;
constexpr float POS_THREE = 3.0f;
constexpr float ONE_SIXTH = 0.16666666666666666f;  // 1/6,使用更高精度

template <typename T>
class HardSwishV2 {
public:
    __aicore__ inline HardSwishV2() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const HardSwishV2TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    TBuf<QuePosition::VECCALC> tmpBuf;    // 临时buffer用于中间计算
    TBuf<QuePosition::VECCALC> xFloatBuf; // 用于存储x的float转换

    int64_t coreDataNum;
    int64_t tileNum;
    int64_t tileDataNum;
    int64_t tailDataNum;
    int64_t processDataNum;
};

template <typename T>
__aicore__ inline void HardSwishV2<T>::Init(GM_ADDR x, GM_ADDR y, const HardSwishV2TilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");

    uint32_t coreId = AscendC::GetBlockIdx();
    int64_t formerNum = tilingData->formerNum;
    int64_t formerLength = tilingData->formerLength;
    int64_t tailLength = tilingData->tailLength;

    // 计算当前核处理的数据量和起始偏移
    int64_t offset = 0;
    if (coreId < formerNum) {
        // 大核
        this->coreDataNum = formerLength;
        offset = coreId * formerLength;
    } else {
        // 小核
        this->coreDataNum = tailLength;
        offset = formerNum * formerLength + (coreId - formerNum) * tailLength;
    }

    this->tileDataNum = tilingData->tileDataNum;
    this->tileNum = tilingData->tileNum;
    this->tailDataNum = tilingData->tailDataNum;

    // 设置Global Tensor
    inputGMX.SetGlobalBuffer((__gm__ T*)x + offset, this->coreDataNum);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, this->coreDataNum);

    // 初始化Queue
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(tmpBuf, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(xFloatBuf, this->tileDataNum * sizeof(float));
}

template <typename T>
__aicore__ inline void HardSwishV2<T>::CopyIn(int32_t progress)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(this->processDataNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    
    AscendC::DataCopyPadParams padParams{false, 0, 0, 0};
    AscendC::DataCopyPad(xLocal, inputGMX[progress * this->tileDataNum], copyParams, padParams);
    
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void HardSwishV2<T>::Compute(int32_t progress)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // HardSwish计算: y = x * ReLU6(x + 3) / 6
    // 优化: 使用高阶API减少指令数量
    uint32_t dataNum = static_cast<uint32_t>(this->processDataNum);

    LocalTensor<float> tmpLocal = tmpBuf.Get<float>();
    LocalTensor<float> xFloat = xFloatBuf.Get<float>();
    
    // 优化: 减少PipeBarrier使用,让指令自动依赖
    // 如果T是float，直接使用xLocal；否则需要Cast
    if constexpr (std::is_same<T, float>::value) {
        // T已经是float，直接使用
        AscendC::Adds(tmpLocal, xLocal, (float)POS_THREE, dataNum);
    } else {
        // T是half或bfloat16_t，先转换到float并保存，避免重复转换
        // 对于BF16使用CAST_NONE，对于FP16使用CAST_RINT
        if constexpr (std::is_same<T, bfloat16_t>::value) {
            AscendC::Cast(xFloat, xLocal, AscendC::RoundMode::CAST_NONE, dataNum);
        } else {
            AscendC::Cast(xFloat, xLocal, AscendC::RoundMode::CAST_RINT, dataNum);
        }
        // 移除PipeBarrier,让后续指令自动等待Cast完成
        AscendC::Adds(tmpLocal, xFloat, (float)POS_THREE, dataNum);
    }

    // tmp = ReLU6(x + 3) = min(max(x + 3, 0), 6)
    AscendC::Maxs(tmpLocal, tmpLocal, (float)0.0, dataNum);
    AscendC::Mins(tmpLocal, tmpLocal, (float)6.0, dataNum);

    // tmp = ReLU6(x + 3) / 6
    // 使用乘法代替除法以提高精度
    AscendC::Muls(tmpLocal, tmpLocal, (float)ONE_SIXTH, dataNum);

    // y = x * (ReLU6(x + 3) / 6)
    if constexpr (std::is_same<T, float>::value) {
        // T已经是float，直接使用xLocal
        AscendC::Mul(tmpLocal, xLocal, tmpLocal, dataNum);
        AscendC::DataCopy(yLocal, tmpLocal, dataNum);
    } else {
        // T是half或bfloat16_t，使用之前转换好的xFloat
        AscendC::Mul(tmpLocal, xFloat, tmpLocal, dataNum);
        // 移除PipeBarrier,让Cast自动等待Mul完成
        // 对于BF16使用CAST_ROUND，对于FP16使用CAST_RINT
        if constexpr (std::is_same<T, bfloat16_t>::value) {
            AscendC::Cast(yLocal, tmpLocal, AscendC::RoundMode::CAST_ROUND, dataNum);
        } else {
            AscendC::Cast(yLocal, tmpLocal, AscendC::RoundMode::CAST_RINT, dataNum);
        }
    }

    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void HardSwishV2<T>::CopyOut(int32_t progress)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(this->processDataNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    
    AscendC::DataCopyPad(outputGMY[progress * this->tileDataNum], yLocal, copyParams);
    
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void HardSwishV2<T>::Process()
{
    int32_t loopCount = static_cast<int32_t>(this->tileNum);
    this->processDataNum = this->tileDataNum;

    // 优化: 实现三段式流水线并行,充分利用双缓冲机制
    if (loopCount == 1) {
        // 单次迭代,直接执行
        CopyIn(0);
        Compute(0);
        CopyOut(0);
        return;
    }

    // 流水线启动阶段: 搬入第一个tile
    CopyIn(0);
    
    // 流水线主体: 三段式并行执行
    for (int32_t i = 0; i < loopCount - 1; i++) {
        if (i == loopCount - 2) {
            this->processDataNum = this->tailDataNum;
        }
        
        // 三段式流水线: 当前tile计算 + 下一tile搬入 + 上一tile搬出
        CopyIn(i + 1);
        Compute(i);
        CopyOut(i);
    }
    
    // 流水线收尾阶段: 处理最后一个tile
    Compute(loopCount - 1);
    CopyOut(loopCount - 1);
}

} // namespace HardSwishV2Op

#endif // HARD_SWISH_V2_H
