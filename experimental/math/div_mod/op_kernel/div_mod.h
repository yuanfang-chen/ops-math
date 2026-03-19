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
 * \file div_mod.h
 * \brief DivMod 算子的 Ascend C Kernel 实现。
 *
 * 功能：对同 shape 的输入 x、y 逐元素计算 floor division 的商 q 和余数 r。
 *       q = floor(x / y)
 *       r = x - q * y
 * 支持数据类型：float32、float16（float16 内部提升到 float32 计算以保证精度）。
 * 限制：要求 x.shape == y.shape，不支持广播。
 */
#ifndef DIV_MOD_H
#define DIV_MOD_H

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "div_mod_tiling_data.h"
#include "div_mod_tiling_key.h"

namespace NsDivMod {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 双缓冲，流水线 CopyIn / Compute / CopyOut 交叠

template <typename T>
class DivMod {
public:
    __aicore__ inline DivMod(){};

    /**
     * @brief 初始化：从 tiling 数据中获取当前 core 的分片信息，分配 UB 缓冲区。
     * @param x  输入 x 的 Global Memory 地址
     * @param y  输入 y 的 Global Memory 地址
     * @param q  输出商 q 的 Global Memory 地址
     * @param r  输出余数 r 的 Global Memory 地址
     * @param tilingData  Host 侧计算好的 tiling 元数据
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR q, GM_ADDR r,
                                const DivModTilingData* tilingData);

    /**
     * @brief 主处理流程：按 tile 循环执行 CopyIn -> Compute -> CopyOut。
     */
    __aicore__ inline void Process();

private:
    /** @brief 将当前 tile 的 x、y 数据从 GM 拷贝到 UB。 */
    __aicore__ inline void CopyIn(int32_t progress);
    /** @brief 将当前 tile 的 q、r 结果从 UB 写回 GM。 */
    __aicore__ inline void CopyOut(int32_t progress);
    /**
     * @brief 对当前 tile 执行 DivMod 向量计算。
     *        float32 路径：Div -> Floor -> Mul -> Sub
     *        float16 路径：Cast(fp16->fp32) -> Div -> Floor -> Mul -> Sub -> Cast(fp32->fp16)
     */
    __aicore__ inline void Compute(int32_t progress);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueQ_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueR_;

    // float16 计算时用于存放提升到 float32 的中间结果
    TBuf<TPosition::VECCALC> calcBufX_;
    TBuf<TPosition::VECCALC> calcBufY_;
    TBuf<TPosition::VECCALC> calcBufQ_;
    TBuf<TPosition::VECCALC> calcBufR_;

    GlobalTensor<T> inputGMX_;
    GlobalTensor<T> inputGMY_;
    GlobalTensor<T> outputGMQ_;
    GlobalTensor<T> outputGMR_;

    int64_t blockStart_ = 0;         // 当前 core 负责的起始元素偏移
    int64_t tileNum_ = 0;            // 当前 core 需要处理的 tile 数
    uint32_t tileLength_ = 0;        // 每个 tile 的对齐长度（元素数）
    uint32_t coreLength_ = 0;        // 当前 core 分到的对齐总长度
    uint32_t coreRealLength_ = 0;    // 当前 core 分到的实际有效长度（<= coreLength_）
    uint32_t lastTileLength_ = 0;    // 最后一个 tile 的对齐长度
    uint32_t lastTileRealLength_ = 0;// 最后一个 tile 的实际有效长度
    int64_t totalLength_ = 0;        // 输出总元素数
};

// ============================================================================
// Init：根据 tiling 信息计算当前 core 的分片参数并初始化缓冲区
// ============================================================================
template <typename T>
__aicore__ inline void DivMod<T>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR q, GM_ADDR r, const DivModTilingData* tilingData)
{
    totalLength_ = tilingData->totalLength;

    // 根据 core 编号确定当前 core 负责的数据范围
    if (AscendC::GetBlockIdx() < tilingData->formerNum) {
        coreLength_ = tilingData->formerLength;
        blockStart_ = tilingData->formerLength * AscendC::GetBlockIdx();
    } else {
        coreLength_ = tilingData->tailLength;
        blockStart_ = tilingData->formerLength * tilingData->formerNum +
                      tilingData->tailLength * (AscendC::GetBlockIdx() - tilingData->formerNum);
    }

    // 计算实际有效长度（对齐后的 coreLength_ 可能超出 totalLength_）
    uint32_t maxGlobalIdx = blockStart_ + coreLength_;
    if (maxGlobalIdx > tilingData->totalLength) {
        coreRealLength_ = coreLength_ - (maxGlobalIdx - tilingData->totalLength);
    } else {
        coreRealLength_ = coreLength_;
    }

    // 计算 tile 划分
    uint32_t alignNum = tilingData->alignNum;
    if (alignNum == 0) alignNum = 8;
    tileLength_ = (coreLength_ / BUFFER_NUM / alignNum) * alignNum;
    // 限制单个 tile 最大长度，防止 UB 溢出（约 128KB）
    uint32_t maxTileLength = 4096 / alignNum * alignNum;
    if (tileLength_ > maxTileLength) {
        tileLength_ = maxTileLength;
    }
    if (tileLength_ == 0) tileLength_ = alignNum;

    tileNum_ = (coreLength_ + tileLength_ - 1) / tileLength_;
    if (tileNum_ > 0) {
        lastTileLength_ = coreLength_ - tileLength_ * (tileNum_ - 1);
    } else {
        lastTileLength_ = 0;
    }

    int64_t tempLastReal = (int64_t)coreRealLength_ - (int64_t)tileLength_ * (tileNum_ - 1);
    lastTileRealLength_ = tempLastReal > 0 ? tempLastReal : 0;

    // 绑定 Global Memory
    inputGMX_.SetGlobalBuffer((__gm__ T*)x, totalLength_);
    inputGMY_.SetGlobalBuffer((__gm__ T*)y, totalLength_);
    outputGMQ_.SetGlobalBuffer((__gm__ T*)q, totalLength_);
    outputGMR_.SetGlobalBuffer((__gm__ T*)r, totalLength_);

    // 分配 UB 缓冲区
    pipe_.InitBuffer(inputQueueX_, BUFFER_NUM, tileLength_ * sizeof(T));
    pipe_.InitBuffer(inputQueueY_, BUFFER_NUM, tileLength_ * sizeof(T));
    pipe_.InitBuffer(outputQueueQ_, BUFFER_NUM, tileLength_ * sizeof(T));
    pipe_.InitBuffer(outputQueueR_, BUFFER_NUM, tileLength_ * sizeof(T));

    // float16 需要额外的 float32 中间缓冲区
    if constexpr (std::is_same_v<T, half>) {
        pipe_.InitBuffer(calcBufX_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(calcBufY_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(calcBufQ_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(calcBufR_, tileLength_ * sizeof(float));
    }
}

// ============================================================================
// CopyIn：将当前 tile 的 x、y 数据从 GM 搬运到 UB
// ============================================================================
template <typename T>
__aicore__ inline void DivMod<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX_.AllocTensor<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY_.AllocTensor<T>();
    uint32_t currentTileLen = (progress == tileNum_ - 1) ? lastTileLength_ : tileLength_;
    AscendC::DataCopy(xLocal, inputGMX_[blockStart_ + progress * tileLength_], currentTileLen);
    AscendC::DataCopy(yLocal, inputGMY_[blockStart_ + progress * tileLength_], currentTileLen);
    inputQueueX_.EnQue(xLocal);
    inputQueueY_.EnQue(yLocal);
}

// ============================================================================
// CopyOut：将当前 tile 的 q、r 结果从 UB 写回 GM
// ============================================================================
template <typename T>
__aicore__ inline void DivMod<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> qLocal = outputQueueQ_.DeQue<T>();
    AscendC::LocalTensor<T> rLocal = outputQueueR_.DeQue<T>();
    uint32_t currentTileLen = (progress == tileNum_ - 1) ? lastTileLength_ : tileLength_;
    AscendC::DataCopy(outputGMQ_[blockStart_ + progress * tileLength_], qLocal, currentTileLen);
    AscendC::DataCopy(outputGMR_[blockStart_ + progress * tileLength_], rLocal, currentTileLen);
    outputQueueQ_.FreeTensor(qLocal);
    outputQueueR_.FreeTensor(rLocal);
}

// ============================================================================
// Compute：对当前 tile 执行 DivMod 向量计算
//   q = floor(x / y)
//   r = x - q * y
// 当最后一个 tile 的实际长度 < 对齐长度时，通过 SetVectorMask 屏蔽多余 lane。
// ============================================================================
template <typename T>
__aicore__ inline void DivMod<T>::Compute(int32_t progress)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX_.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY_.DeQue<T>();
    AscendC::LocalTensor<T> qLocal = outputQueueQ_.AllocTensor<T>();
    AscendC::LocalTensor<T> rLocal = outputQueueR_.AllocTensor<T>();

    uint32_t currentTileLen = (progress == tileNum_ - 1) ? lastTileLength_ : tileLength_;
    uint32_t currentRealLen = (progress == tileNum_ - 1) ? lastTileRealLength_ : tileLength_;

    // 设置向量掩码：仅处理有效元素
    if (currentRealLen < currentTileLen) {
        AscendC::SetVectorMask<T, AscendC::MaskMode::COUNTER>(currentRealLen);
    } else {
        AscendC::SetVectorMask<T, AscendC::MaskMode::NORMAL>(currentTileLen);
    }

    if constexpr (std::is_same_v<T, half>) {
        // float16 路径：提升到 float32 计算，避免精度损失
        if (currentRealLen < currentTileLen) {
            AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(currentRealLen);
        } else {
            AscendC::SetVectorMask<float, AscendC::MaskMode::NORMAL>(currentTileLen);
        }

        LocalTensor<float> xF32 = calcBufX_.Get<float>();
        LocalTensor<float> yF32 = calcBufY_.Get<float>();
        LocalTensor<float> qF32 = calcBufQ_.Get<float>();
        LocalTensor<float> rF32 = calcBufR_.Get<float>();

        Cast(xF32, xLocal, RoundMode::CAST_NONE, currentTileLen);
        Cast(yF32, yLocal, RoundMode::CAST_NONE, currentTileLen);
        Div(qF32, xF32, yF32, currentTileLen);
        Floor(qF32, qF32, currentTileLen);
        Mul(rF32, qF32, yF32, currentTileLen);
        Sub(rF32, xF32, rF32, currentTileLen);

        // 转回 float16
        if (currentRealLen < currentTileLen) {
            AscendC::SetVectorMask<T, AscendC::MaskMode::COUNTER>(currentRealLen);
        } else {
            AscendC::SetVectorMask<T, AscendC::MaskMode::NORMAL>(currentTileLen);
        }
        Cast(qLocal, qF32, RoundMode::CAST_NONE, currentTileLen);
        Cast(rLocal, rF32, RoundMode::CAST_NONE, currentTileLen);
    } else {
        // float32 路径：直接向量计算
        Div(qLocal, xLocal, yLocal, currentTileLen);
        Floor(qLocal, qLocal, currentTileLen);
        Mul(rLocal, qLocal, yLocal, currentTileLen);
        Sub(rLocal, xLocal, rLocal, currentTileLen);
    }
    AscendC::ResetMask();

    outputQueueQ_.EnQue<T>(qLocal);
    outputQueueR_.EnQue<T>(rLocal);
    inputQueueX_.FreeTensor(xLocal);
    inputQueueY_.FreeTensor(yLocal);
}

// ============================================================================
// Process：按 tile 循环驱动 CopyIn -> Compute -> CopyOut 流水线
// ============================================================================
template <typename T>
__aicore__ inline void DivMod<T>::Process()
{
    for (int32_t i = 0; i < tileNum_; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

} // namespace NsDivMod
#endif // DIV_MOD_H
