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
 * \file reduce_all.h
 * \brief ReduceAll kernel implementation
 */

#ifndef REDUCE_ALL_H_
#define REDUCE_ALL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "reduce_all_tiling_data.h"
#include "reduce_all_tiling_key.h"

namespace NsReduceAll {

using namespace AscendC;

constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t MAX_DIMS = 8;

class KernelReduceAll {
public:
    __aicore__ inline KernelReduceAll() {}

    __aicore__ inline void Init(GM_ADDR selfGM, GM_ADDR outGM,
                                const ReduceAllTilingData* tilingData);

    __aicore__ inline void Process();

private:
    const ReduceAllTilingData* tiling_;

    GlobalTensor<int8_t> inputGM_;
    GlobalTensor<int8_t> outputGM_;
    GM_ADDR outGMAddr_;  // 保存输出 GM 地址

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue_;
    TBuf<QuePosition::VECCALC> accumBuf_;
    TBuf<QuePosition::VECCALC> tmpBuf_;  // 用于类型转换的临时缓冲区

    uint32_t coreId_;
    uint32_t myTileStart_;
    uint32_t myTileEnd_;

    __aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t alignment);
    __aicore__ inline void InitOutputGM();
    __aicore__ inline void ComputeCoreRange();
    __aicore__ inline void InitBuffers();
    __aicore__ inline void ResetAccumulator();
    __aicore__ inline uint32_t ComputeTileGMOffset(uint32_t tileIdx);
    __aicore__ inline uint32_t ComputeOutputOffset(uint32_t groupId);
    __aicore__ inline void ProcessNormal();
    __aicore__ inline void ComputeTile(LocalTensor<int8_t>& inputLocal);
    __aicore__ inline void ComputeInnerR(LocalTensor<int8_t>& inputLocal,
                                         LocalTensor<int8_t>& accumulator);
    __aicore__ inline void ComputeInnerK(LocalTensor<int8_t>& inputLocal,
                                         LocalTensor<int8_t>& accumulator);
    __aicore__ inline void CopyOut(uint32_t outputOffset);
    __aicore__ inline void ProcessAllReduce();
    __aicore__ inline void DuplicateInt8(LocalTensor<int8_t>& dst, int8_t value, uint32_t count);
};

__aicore__ inline uint32_t KernelReduceAll::AlignUp(uint32_t value, uint32_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

/**
 * @brief 使用 int16_t Duplicate 模拟 int8_t Duplicate
 * 由于 Duplicate 不支持 int8_t，使用 int16_t 来填充
 */
__aicore__ inline void KernelReduceAll::DuplicateInt8(LocalTensor<int8_t>& dst, int8_t value, uint32_t count) {
    // 将两个 int8 值打包成一个 int16 值
    // 例如：value=1 -> int16 = 0x0101 = 257
    int16_t packedValue = static_cast<int16_t>((static_cast<uint8_t>(value) << 8) | static_cast<uint8_t>(value));
    
    // 重新解释为 int16_t 类型的 LocalTensor
    LocalTensor<int16_t> dstInt16 = dst.ReinterpretCast<int16_t>();
    
    // 计算需要填充的 int16 元素数量（向上取整）
    uint32_t countInt16 = (count + 1) / 2;
    
    Duplicate(dstInt16, packedValue, countInt16);
}

__aicore__ inline void KernelReduceAll::Init(GM_ADDR selfGM, GM_ADDR outGM,
                                              const ReduceAllTilingData* tilingData) {
    tiling_ = tilingData;
    coreId_ = GetBlockIdx();
    outGMAddr_ = outGM;  // 保存地址

    uint32_t inputSize = static_cast<uint32_t>(tiling_->totalInputSize);
    uint32_t outputSize = static_cast<uint32_t>(tiling_->totalOutputSize);

    inputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(selfGM), inputSize);
    outputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(outGM), outputSize);

    InitOutputGM();

    if (tiling_->isEmptyInput) {
        return;
    }

    ComputeCoreRange();
    InitBuffers();
}

__aicore__ inline void KernelReduceAll::Process() {
    if (tiling_->isEmptyInput) {
        return;
    }

    if (tiling_->isAllReduce) {
        ProcessAllReduce();
    } else {
        ProcessNormal();
    }
}

__aicore__ inline void KernelReduceAll::InitOutputGM() {
    if (coreId_ != 0) {
        // SyncAll();
        return;
    }

    uint32_t outputSize = static_cast<uint32_t>(tiling_->totalOutputSize);
    if (outputSize == 0) {
        // SyncAll();
        return;
    }

    // 使用 int16_t 类型的 GlobalTensor 来填充
    GlobalTensor<int16_t> outputGMInt16;
    outputGMInt16.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(outGMAddr_), (outputSize + 1) / 2);

    uint32_t fillSizeInt16 = (outputSize + 1) / 2;
    // 0x0101 表示两个连续的 int8 值都是 1
    int16_t fillValue = static_cast<int16_t>(0x0101);
    Fill(outputGMInt16, fillSizeInt16, fillValue);

    // TEventID eventIdMTE3ToMTE2 = static_cast<TEventID>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    // SetFlag<HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
    // WaitFlag<HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);

    // SyncAll();
}

__aicore__ inline void KernelReduceAll::ComputeCoreRange() {
    uint32_t totalTiles = tiling_->totalTileCount;
    uint32_t coreNum = tiling_->coreNum;

    if (coreId_ >= coreNum) {
        myTileStart_ = 0;
        myTileEnd_ = 0;
        return;
    }

    uint32_t tilesPerCore = totalTiles / coreNum;
    uint32_t remainder = totalTiles % coreNum;

    if (coreId_ < remainder) {
        myTileStart_ = coreId_ * (tilesPerCore + 1);
        myTileEnd_ = myTileStart_ + tilesPerCore + 1;
    } else {
        myTileStart_ = remainder * (tilesPerCore + 1) + (coreId_ - remainder) * tilesPerCore;
        myTileEnd_ = myTileStart_ + tilesPerCore;
    }
}

__aicore__ inline void KernelReduceAll::InitBuffers() {
    uint32_t tileSizeAligned = tiling_->tileSizeAligned;
    uint32_t tileKSizeAligned = AlignUp(tiling_->tileKSize, BLOCK_SIZE);

    pipe_.InitBuffer(inputQueue_, BUFFER_NUM, tileSizeAligned);
    pipe_.InitBuffer(outputQueue_, BUFFER_NUM, tileKSizeAligned);
    pipe_.InitBuffer(accumBuf_, tileKSizeAligned);
    pipe_.InitBuffer(tmpBuf_, tileKSizeAligned);
}

__aicore__ inline void KernelReduceAll::ResetAccumulator() {
    LocalTensor<int8_t> accumulator = accumBuf_.Get<int8_t>();
    uint32_t tileKSizeAligned = AlignUp(tiling_->tileKSize, BLOCK_SIZE);
    DuplicateInt8(accumulator, static_cast<int8_t>(1), tileKSizeAligned);
}

__aicore__ inline uint32_t KernelReduceAll::ComputeTileGMOffset(uint32_t tileIdx) {
    uint32_t remainder = tileIdx;
    uint32_t indices[MAX_DIMS] = {0};

    for (int32_t i = MAX_DIMS - 1; i > static_cast<int32_t>(tiling_->splitAxisIndex); --i) {
        uint32_t dimVal = tiling_->dims[i];
        indices[i] = remainder % dimVal;
        remainder = remainder / dimVal;
    }

    uint32_t splitOuterIdx = remainder % tiling_->splitAxisOuter;

    uint64_t offset = 0;
    uint64_t stride = 1;

    for (uint32_t i = 0; i < tiling_->splitAxisIndex; ++i) {
        stride *= tiling_->dims[i];
    }

    offset = static_cast<uint64_t>(splitOuterIdx) * tiling_->splitAxisInner * stride;
    stride *= tiling_->dims[tiling_->splitAxisIndex];

    for (uint32_t i = tiling_->splitAxisIndex + 1; i < MAX_DIMS; ++i) {
        offset += static_cast<uint64_t>(indices[i]) * stride;
        stride *= tiling_->dims[i];
    }

    return static_cast<uint32_t>(offset);
}

__aicore__ inline uint32_t KernelReduceAll::ComputeOutputOffset(uint32_t groupId) {
    return groupId * tiling_->tileKSize;
}

__aicore__ inline void KernelReduceAll::ProcessNormal() {
    if (myTileStart_ >= myTileEnd_) {
        return;
    }

    uint32_t tilesPerGroup = tiling_->leftRSize;
    ResetAccumulator();
    uint32_t currentGroupId = myTileStart_ / tilesPerGroup;

    for (uint32_t tileIdx = myTileStart_; tileIdx < myTileEnd_; ++tileIdx) {
        uint32_t groupId = tileIdx / tilesPerGroup;

        if (groupId != currentGroupId) {
            uint32_t prevOutputOffset = ComputeOutputOffset(currentGroupId);
            CopyOut(prevOutputOffset);
            ResetAccumulator();
            currentGroupId = groupId;
        }

        uint32_t gmOffset = ComputeTileGMOffset(tileIdx);

        LocalTensor<int8_t> inputLocal = inputQueue_.AllocTensor<int8_t>();
        DataCopy(inputLocal, inputGM_[gmOffset], tiling_->tileSizeAligned);
        inputQueue_.EnQue(inputLocal);

        LocalTensor<int8_t> computeLocal = inputQueue_.DeQue<int8_t>();
        ComputeTile(computeLocal);
        inputQueue_.FreeTensor(computeLocal);
    }

    uint32_t lastOutputOffset = ComputeOutputOffset(currentGroupId);
    CopyOut(lastOutputOffset);
}

__aicore__ inline void KernelReduceAll::ComputeTile(LocalTensor<int8_t>& inputLocal) {
    LocalTensor<int8_t> accumulator = accumBuf_.Get<int8_t>();

    if (tiling_->isKRKR) {
        ComputeInnerR(inputLocal, accumulator);
    } else {
        ComputeInnerK(inputLocal, accumulator);
    }
}

__aicore__ inline void KernelReduceAll::ComputeInnerR(LocalTensor<int8_t>& inputLocal,
                                                       LocalTensor<int8_t>& accumulator) {
    uint32_t tileKSize = tiling_->tileKSize;
    uint32_t tileRSize = tiling_->tileRSize;

    for (uint32_t k = 0; k < tileKSize; ++k) {
        uint32_t offset = k * tileRSize;
        int8_t minVal = 1;

        for (uint32_t r = 0; r < tileRSize; ++r) {
            int8_t val = inputLocal.GetValue(offset + r);
            if (val < minVal) {
                minVal = val;
                if (minVal == 0) {
                    break;
                }
            }
        }

        int8_t accVal = accumulator.GetValue(k);
        if (minVal < accVal) {
            accumulator.SetValue(k, minVal);
        }
    }
}

__aicore__ inline void KernelReduceAll::ComputeInnerK(LocalTensor<int8_t>& inputLocal,
                                                       LocalTensor<int8_t>& accumulator) {
    uint32_t tileKSize = tiling_->tileKSize;
    uint32_t tileRSize = tiling_->tileRSize;

    for (uint32_t k = 0; k < tileKSize; ++k) {
        int8_t minVal = 1;

        for (uint32_t r = 0; r < tileRSize; ++r) {
            uint32_t offset = r * tileKSize + k;
            int8_t val = inputLocal.GetValue(offset);
            if (val < minVal) {
                minVal = val;
                if (minVal == 0) {
                    break;
                }
            }
        }

        int8_t accVal = accumulator.GetValue(k);
        if (minVal < accVal) {
            accumulator.SetValue(k, minVal);
        }
    }
}

__aicore__ inline void KernelReduceAll::CopyOut(uint32_t outputOffset) {
    LocalTensor<int8_t> accumulator = accumBuf_.Get<int8_t>();
    uint32_t tileKSizeAligned = AlignUp(tiling_->tileKSize, BLOCK_SIZE);

    LocalTensor<int8_t> outLocal = outputQueue_.AllocTensor<int8_t>();
    DataCopy(outLocal, accumulator, tileKSizeAligned);
    outputQueue_.EnQue(outLocal);

    LocalTensor<int8_t> outData = outputQueue_.DeQue<int8_t>();

    // SetAtomicMin<int8_t>();
    DataCopy(outputGM_[outputOffset], outData, tileKSizeAligned);
    // SetAtomicNone();

    outputQueue_.FreeTensor(outData);
}

__aicore__ inline void KernelReduceAll::ProcessAllReduce() {
    uint64_t inputSize = tiling_->totalInputSize;
    uint32_t coreNum = tiling_->coreNum;

    if (coreId_ >= coreNum) {
        return;
    }

    uint64_t elementsPerCore = inputSize / coreNum;
    uint64_t remainder = inputSize % coreNum;

    uint64_t myStart, myCount;
    if (coreId_ < remainder) {
        myStart = coreId_ * (elementsPerCore + 1);
        myCount = elementsPerCore + 1;
    } else {
        myStart = remainder * (elementsPerCore + 1) + (coreId_ - remainder) * elementsPerCore;
        myCount = elementsPerCore;
    }

    if (myCount == 0) {
        return;
    }

    int8_t localMin = 1;
    uint32_t tileSize = tiling_->tileSize;
    uint64_t processedCount = 0;

    while (processedCount < myCount && localMin != 0) {
        uint64_t remaining = myCount - processedCount;
        uint32_t currentTileSize = (remaining < tileSize) ?
                                    static_cast<uint32_t>(remaining) : tileSize;
        uint32_t currentTileSizeAligned = AlignUp(currentTileSize, BLOCK_SIZE);

        uint32_t gmOffset = static_cast<uint32_t>(myStart + processedCount);

        LocalTensor<int8_t> inputLocal = inputQueue_.AllocTensor<int8_t>();
        DataCopy(inputLocal, inputGM_[gmOffset], currentTileSizeAligned);
        inputQueue_.EnQue(inputLocal);

        LocalTensor<int8_t> computeLocal = inputQueue_.DeQue<int8_t>();

        for (uint32_t i = 0; i < currentTileSize && localMin != 0; ++i) {
            int8_t val = computeLocal.GetValue(i);
            if (val < localMin) {
                localMin = val;
            }
        }

        inputQueue_.FreeTensor(computeLocal);
        processedCount += currentTileSize;
    }

    LocalTensor<int8_t> resultBuffer = outputQueue_.AllocTensor<int8_t>();
    DuplicateInt8(resultBuffer, localMin, BLOCK_SIZE);
    outputQueue_.EnQue(resultBuffer);

    LocalTensor<int8_t> outData = outputQueue_.DeQue<int8_t>();

    SetAtomicMin<int8_t>();
    DataCopy(outputGM_[0], outData, BLOCK_SIZE);
    SetAtomicNone();

    outputQueue_.FreeTensor(outData);
}

}  // namespace NsReduceAll

#endif  // REDUCE_ALL_H_