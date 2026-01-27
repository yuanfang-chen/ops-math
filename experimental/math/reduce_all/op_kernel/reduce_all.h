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
 *
 * 简化设计实现：
 * 1. 按元素均匀切分到各核心
 * 2. 每个核心处理自己的连续数据段
 * 3. 在 Kernel 中处理复杂的坐标转换和规约逻辑
 * 4. 使用原子 min 写出保证正确性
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

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue_;
    TBuf<QuePosition::VECCALC> workBuf_;      // fp16 工作缓冲区
    TBuf<QuePosition::VECCALC> reduceBuf_;    // 归约中间结果缓冲区

    uint32_t coreId_;
    uint64_t myStart_;    // 当前核心处理的起始元素索引
    uint64_t myCount_;    // 当前核心处理的元素数量
    uint32_t tileSize_;   // 当前 tile 的元素数量

    __aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t alignment);
    __aicore__ inline void ComputeCoreRange();
    __aicore__ inline void InitOutput();

    // 坐标转换函数
    __aicore__ inline void LinearToCoord(uint64_t linearIdx, uint32_t* coords);
    __aicore__ inline uint64_t CoordToOutputLinear(const uint32_t* coords);

    // CopyIn 方法
    __aicore__ inline void TileCopyIn(uint64_t gmOffset, uint32_t copySize);

    // CopyOut 方法
    __aicore__ inline void CopyOutSingle(uint32_t outputIdx, half value);
    __aicore__ inline void CopyOutBatch(uint64_t gmOffset, LocalTensor<int8_t>& data, uint32_t count);
    __aicore__ inline void CopyOutFromAccum(LocalTensor<half>& accumLocal, uint32_t gmOffset, uint32_t outputSize);

    // 主处理流程
    __aicore__ inline void ProcessAllReduce();
    __aicore__ inline void ProcessRK();
    __aicore__ inline void ProcessKR();
    __aicore__ inline void ProcessGeneral();

    // Tile 处理
    __aicore__ inline void ProcessTile(uint64_t tileStart, uint32_t tileSize);

    // 辅助函数
    __aicore__ inline void FillInt8One(LocalTensor<int8_t>& dst, int8_t value, uint32_t count);
};

// ======================== Init 方法 ========================

__aicore__ inline void KernelReduceAll::Init(GM_ADDR selfGM, GM_ADDR outGM,
                                              const ReduceAllTilingData* tilingData) {
    tiling_ = tilingData;
    if (tiling_->isEmptyInput) {
        return;
    }

    coreId_ = GetBlockIdx();
    InitOutput();
    
    uint64_t totalInputSize = tiling_->totalInputSize;
    uint64_t totalOutputSize = tiling_->totalOutputSize;
    inputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(selfGM), totalInputSize);
    outputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(outGM), totalOutputSize);

    tileSize = tiling_->tileSize;
    pipe_.InitBuffer(inputQueue_, BUFFER_NUM, tileSize);    // 输入队列：用于读取 tile 数据
    pipe_.InitBuffer(outputQueue_, BUFFER_NUM, tileSize);   // 输出队列：用于写出结果
    pipe_.InitBuffer(workBuf_, tileSize);                   // 工作缓冲区：fp16 中间计算
    pipe_.InitBuffer(reduceBuf_, tileSize);                 // 归约结果缓冲区

    ComputeCoreRange();
}


__aicore__ inline void KernelReduceAll::InitOutput() {
    uint64_t totalOutputSize = tiling_->totalOutputSize;
    uint32_t coreNum = tiling_->coreNum;

    if (coreId_ >= coreNum || totalOutputSize == 0) {
        SyncAll();
        return;
    }

    // 按 int16_t 数量分配
    uint64_t totalInt16Count = totalOutputSize / 2;
    
    if (totalInt16Count == 0) {
        // 只有 1 个字节，core 0 处理
        if (coreId_ == 0) {
            outputGM_.SetValue(0, static_cast<int8_t>(1));
            DataCacheCleanAndInvalid<int8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(outputGM_);
        }
        SyncAll();
        return;
    }

    uint64_t int16PerCore = totalInt16Count / coreNum;
    uint64_t myInt16Start = coreId_ * int16PerCore;
    uint64_t myInt16Count = (coreId_ == coreNum - 1) ? (totalInt16Count - myInt16Start) : int16PerCore;

    if (myInt16Count > 0) {
        GlobalTensor<int16_t> outputGMInt16;
        outputGMInt16.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(outputGM_.GetPhyAddr()), totalInt16Count);
        Fill(outputGMInt16[myInt16Start], myInt16Count, static_cast<int16_t>(0x0101));
    }

    // 最后一个核心处理尾部奇数字节
    if (coreId_ == coreNum - 1 && (totalOutputSize & 1)) {
        outputGM_.SetValue(totalOutputSize - 1, static_cast<int8_t>(1));
        uint64_t cacheLineStart = (totalOutputSize - 1) / 64 * 64;
        DataCacheCleanAndInvalid<int8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(outputGM_[cacheLineStart]);
    }

    SyncAll();
}

__aicore__ inline void KernelReduceAll::ComputeCoreRange() {
    uint32_t coreNum = tiling_->coreNum;

    if (coreId_ >= coreNum) {
        myStart_ = 0;
        myCount_ = 0;
        return;
    }

    uint64_t elementsPerCore = tiling_->elementsPerCore;
    uint32_t largeCoreCount = tiling_->largeCoreCount;

    if (coreId_ < largeCoreCount) {
        myStart_ = coreId_ * (elementsPerCore + 1);
        myCount_ = elementsPerCore + 1;
    } else {
        myStart_ = largeCoreCount * (elementsPerCore + 1) + 
                   (coreId_ - largeCoreCount) * elementsPerCore;
        myCount_ = elementsPerCore;
    }
}


__aicore__ inline uint32_t KernelReduceAll::AlignUp(uint32_t value, uint32_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

__aicore__ inline void KernelReduceAll::FillInt8One(LocalTensor<int8_t>& dst, uint32_t count) {
    constexpr int16_t packedValue = static_cast<int16_t>(0x0101);
    LocalTensor<int16_t> dstInt16 = dst.ReinterpretCast<int16_t>();
    uint32_t countInt16 = (count + 1) / 2;
    Duplicate(dstInt16, packedValue, countInt16);
}

// ======================== CopyIn 方法 ========================

/**
 * @brief 从 GM 读取数据到输入队列
 * @param gmOffset GM 中的起始偏移
 * @param copySize 要读取的字节数
 */
__aicore__ inline void KernelReduceAll::TileCopyIn(uint64_t gmOffset, uint32_t copySize) {
    LocalTensor<int8_t> inputLocal = inputQueue_.AllocTensor<int8_t>();

    DataCopyExtParams readParams;
    readParams.blockCount = 1;
    readParams.blockLen = copySize;
    readParams.srcStride = 0;
    readParams.dstStride = 0;

    DataCopyPadExtParams<int8_t> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;

    DataCopyPad(inputLocal, inputGM_[gmOffset], readParams, padParams);
    inputQueue_.EnQue(inputLocal);
}

// ======================== CopyOut 方法 ========================

/**
 * @brief 使用原子 min 写出单个值到指定输出位置
 * @param outputIdx 输出位置的索引
 * @param value 要写出的值
 */
__aicore__ inline void KernelReduceAll::CopyOutSingle(uint32_t outputIdx, half value) {
    LocalTensor<int8_t> outLocal = outputQueue_.AllocTensor<int8_t>();
    outLocal.SetValue(0, static_cast<int8_t>(value));
    outputQueue_.EnQue(outLocal);

    LocalTensor<int8_t> outData = outputQueue_.DeQue<int8_t>();

    DataCopyExtParams writeParams;
    writeParams.blockCount = 1;
    writeParams.blockLen = 1 * sizeof(int8_t);
    writeParams.srcStride = 0;
    writeParams.dstStride = 0;

    SetAtomicMin<int8_t>();
    DataCopyPad(outputGM_[outputIdx], outData, writeParams);
    SetAtomicNone();

    outputQueue_.FreeTensor(outData);
}

/**
 * @brief 使用原子 min 批量写出数据
 * @param outputIdx 输出起始位置的索引
 * @param data 要写出的数据（已在队列中）
 * @param count 要写出的元素数量
 */
__aicore__ inline void KernelReduceAll::CopyOutBatch(uint64_t gmOffset, LocalTensor<int8_t>& data, uint32_t count) {
    DataCopyExtParams writeParams;
    writeParams.blockCount = 1;
    writeParams.blockLen = count;
    writeParams.srcStride = 0;
    writeParams.dstStride = 0;

    SetAtomicMin<int8_t>();
    DataCopyPad(outputGM_[gmOffset], data, writeParams);
    SetAtomicNone();
}

/**
 * @brief 将累积缓冲区的结果转换并写出
 * @param accumLocal fp16 累积缓冲区
 * @param outputSize 输出元素数量
 */
__aicore__ inline void KernelReduceAll::CopyOutFromAccum(LocalTensor<half>& accumLocal, uint32_t gmOffset, uint32_t outputSize) {

    LocalTensor<int8_t> outLocal = outputQueue_.AllocTensor<int8_t>();
    Cast(outLocal, accumLocal, RoundMode::CAST_ROUND, outputSize);
    outputQueue_.EnQue(outLocal);

    LocalTensor<int8_t> outData = outputQueue_.DeQue<int8_t>();
    CopyOutBatch(gmOffset, outData, outputSize);
    outputQueue_.FreeTensor(outData);
}

// ======================== 坐标转换方法 ========================

/**
 * @brief 将一维线性索引转换为融合后的多维坐标
 */
__aicore__ inline void KernelReduceAll::LinearToCoord(uint64_t linearIdx, uint32_t* coords) {
    uint64_t remaining = linearIdx;
    for (uint32_t i = 0; i < tiling_->fusedDimCount; ++i) {
        uint32_t stride = tiling_->fusedStrides[i];
        coords[i] = static_cast<uint32_t>(remaining / stride);
        remaining = remaining % stride;
    }
}

/**
 * @brief 将融合坐标转换为输出的一维线性索引
 * 只考虑 K 轴的坐标
 */
__aicore__ inline uint64_t KernelReduceAll::CoordToOutputLinear(const uint32_t* coords) {
    uint64_t outputIdx = 0;
    uint32_t outputDimIdx = 0;

    for (uint32_t i = 0; i < tiling_->fusedDimCount; ++i) {
        if (tiling_->fusedAxes[i] == 0) {  // K 轴
            outputIdx += static_cast<uint64_t>(coords[i]) * tiling_->outputStrides[outputDimIdx];
            outputDimIdx++;
        }
    }

    return outputIdx;
}

// ======================== Process 主流程 ========================

__aicore__ inline void KernelReduceAll::Process() {
    if (tiling_->isEmptyInput) {
        if (coreId_ == 0 && tiling_->isAllReduce) {
            LocalTensor<int8_t> outLocal = outputQueue_.AllocTensor<int8_t>();
            FillInt8One(outLocal, BLOCK_SIZE);
            outputQueue_.EnQue(outLocal);

            LocalTensor<int8_t> outData = outputQueue_.DeQue<int8_t>();

            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = 1;
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(outputGM_[0], outData, copyParams);

            outputQueue_.FreeTensor(outData);
        }
        return;
    }

    // 根据规约模式选择处理函数
    switch (tiling_->reduceMode) {
        case MODE_ALL_REDUCE:
            ProcessAllReduce();
            break;
        case MODE_KR:
            ProcessKR();
            break;
        case MODE_RK:
            ProcessRK();
            break;
        case MODE_GENERAL:
        default:
            ProcessGeneral();
            break;
    }
}

// ======================== 各模式处理方法 ========================

/**
 * @brief 全规约模式：所有元素规约为一个值
 */
__aicore__ inline void KernelReduceAll::ProcessAllReduce() {
    if (myCount_ == 0) {
        return;
    }

    int8_t localMin = 1;
    uint32_t processedCount = 0;

    while (processedCount < myCount_ && localMin != 0) {
        uint32_t remaining = static_cast<uint32_t>(myCount_) - processedCount;
        uint32_t currentTileSize = (remaining < tileSize_) ? remaining : tileSize_;  // 最后一个 tile 可能小于 tileSize_

        // 1. CopyIn
        uint64_t gmOffset = myStart_ + processedCount;
        CopyIn(gmOffset, currentTileSize);

        // 2. Compute
        LocalTensor<int8_t> inputLocal = inputQueue_.DeQue<int8_t>();

        LocalTensor<half> workLocal = workBuf_.Get<half>();
        Cast(workLocal, inputLocal, RoundMode::CAST_NONE, currentTileSize);
        Abs(workLocal, workLocal, currentTileSize);

        LocalTensor<half> reduceLocal = reduceBuf_.Get<half>();
        ReduceMin(reduceLocal, workLocal, workLocal, currentTileSize);
        half tileMin = reduceLocal.GetValue(0);

        if ((float)tileMin < (float)localMin) {
            inputQueue_.FreeTensor(inputLocal);
            localMin = 0;
            break;
        }

        inputQueue_.FreeTensor(inputLocal);
        processedCount += currentTileSize;
    }

    // 3. CopyOut
    CopyOutSingle(0, localMin);
}




/**
 * @brief KR 模式：最内层是 R，外层是 K
 * 
 * 数据布局：[K][R]，连续的 R 个元素需要规约为一个输出
 * 每 R 个连续元素做 reduceMin，得到一个K维向量输出
 */
__aicore__ inline void KernelReduceAll::ProcessKR() {
    if (myCount_ == 0) {
        return;
    }

    uint32_t innerR = tiling_->fusedDims[1];
    uint32_t outerK = tiling_->fusedDims[0];

    uint32_t processedCount = 0;

    while (processedCount < myCount_) {
        uint32_t remaining = static_cast<uint32_t>(myCount_) - processedCount;
        uint32_t currentTileSize = (remaining < tileSize_) ? remaining : tileSize_;  // 最后一个 tile 可能小于 tileSize_
        
        // 1. CopyIn
        uint64_t gmOffset = myStart_ + processedCount;
        TileCopyIn(gmOffset, currentTileSize);   // 只是原封不动考入 currentTileSize 个元素

        // 2. Compute
        LocalTensor<int8_t> inputLocal = inputQueue_.DeQue<int8_t>();
        LocalTensor<half> workLocal = workBuf_.Get<half>();
        
        Cast(workLocal, inputLocal, RoundMode::CAST_NONE, currentTileSize);
        Abs(workLocal, workLocal, currentTileSize);
        
        // 计算 tile 起点对应的 K / R
        uint32_t globalStart = static_cast<uint32_t>(gmOffset);  // 当前tile 的 第一个元素的全局索引
        uint32_t startKIdx = globalStart / innerR;               // 当前tile 第一个元素 对应的 输出K索引
        uint32_t startROffset = globalStart % innerR;            // 当前tile 第一个元素 对应的 输出目前属于第几个R索引

        // 逐段处理
        uint32_t tileOffset = 0;                                 // 当前 tile 中 已经处理的元素 偏移量
        uint32_t currentKIdx = startKIdx;                        // 当前元素 对应的 输出K索引
        uint32_t currentROffset = startROffset;                  // 当前元素 对应的 输出目前属于第几个R索引

        while (tileOffset < currentTileSize) {

            // 计算当前段长
            uint32_t remainingInTile = currentTileSize - tileOffset;     // 对于当前tile来说，还剩多少元素没有处理
            uint32_t remainingInSegment = innerR - currentROffset;       // 对一个段来说，还剩几个元素
            uint32_t segmentLen = (remainingInTile < remainingInSegment) ? remainingInTile : remainingInSegment;

            // 对当前段执行规约求最小值
            half segmentMin = static_cast<half>(1.0f);  // 初始化为最大值
            for (uint32_t i = 0; i < segmentLen; i++) {
                half val = workLocal.GetValue(tileOffset + i);
                if ((float)val < (float)segmentMin) {
                    segmentMin = val;
                    break;
                }
            }

            // 3. CopyOut
            CopyOutSingle(currentKIdx, segmentMin);   // 把当前段的规约结果直接写出

            // 更新偏移和索引
            tileOffset += segmentLen;
            currentROffset += segmentLen;

            // 如果当前 K 段处理完毕，移动到下一个 K
            if (currentROffset >= innerR) {
                currentKIdx++;
                currentROffset = 0;
            }
        }
        inputQueue_.FreeTensor(inputLocal);
        processedCount += currentTileSize;
    }
}



/**
 * @brief RK 模式：最内层是 K，外层是 R
 * 
 * 数据布局：[R][K]，连续的 K 个元素, 每个元素对应一个输出位置
 * K维向量做R次 min 合并 得到结果输出
 */
__aicore__ inline void KernelReduceAll::ProcessRK() {
    if (myCount_ == 0) {
        return;
    }

    uint32_t outerR = tiling_->fusedDims[0];   // R 维度大小（规约维度）
    uint32_t innerK = tiling_->fusedDims[1];   // K 维度大小（保留维度，也是输出大小）

    uint64_t processedCount = 0;

    LocalTensor<half> accumLocal = reduceBuf_.Get<half>();    //积缓冲区，用于累积同一 K 位置的最小值

    while (processedCount < myCount_) {
        // 计算当前 tile 大小
        uint32_t remaining = static_cast<uint32_t>(myCount_) - processedCount;    // 当前核心需要还需要处理的剩余数据
        uint32_t currentTileSize = (remaining < tileSize_) ? 
                                        remaining      // 一个tile就把剩下的处理完了
                                        : tileSize_;   // 多个tile才能把剩下的处理完

        // 1. CopyIn
        uint64_t gmOffset = myStart_ + processedCount;
        TileCopyIn(gmOffset, currentTileSize);

        // 2. Compute
        LocalTensor<int8_t> inputLocal = inputQueue_.DeQue<int8_t>();
        LocalTensor<half> workLocal = workBuf_.Get<half>();

        Cast(workLocal, inputLocal, RoundMode::CAST_NONE, currentTileSize);
        Abs(workLocal, workLocal, currentTileSize);

        // 计算 tile 起点对应的 K / R
        uint32_t globalStart = static_cast<uint32_t>(gmOffset);  // 当前tile 的 第一个元素的全局索引
        uint32_t startRIdx = globalStart / innerK;               // 当前tile 第一个元素 对应的 输出R索引  
        uint32_t startKOffset = globalStart % innerK;            // 当前tile 第一个元素 对应的 输出目前属于第几个K索引

        FillInt8One(accumLocal, innerK);

        // 逐段处理
        uint32_t tileOffset = 0;                // 当前 tile 内的处理偏移
        uint32_t currentKOffset = startKOffset; // 当前元素对应输出的 K 索引

        while (tileOffset < currentTileSize) {
            // 按照 innerK 对齐处理
            uint32_t remainingInTile = currentTileSize - tileOffset;
            uint32_t remainingInSegment = innerK - currentKOffset;
            uint32_t segmentLen = (remainingInTile < remainingInSegment) ? remainingInTile : remainingInSegment;

            // 将当前段的值累积到对应的 K 位置
            for (uint32_t i = 0; i < segmentLen; ++i) {
                // 每个元素 workLocal[tileOffset + i] 对应 accumLocal[currentKOffset + i]
                half val = workLocal.GetValue(tileOffset + i);
                half accVal = accumLocal.GetValue(currentKOffset + i);
                
                // 累积最小值
                if ((float)val < (float)accVal) {
                    accumLocal.SetValue(currentKOffset + i, val);
                }
            }

            // 更新偏移和索引
            tileOffset += segmentLen;
            currentKOffset += segmentLen;

            // 如果当前 R 段处理完毕，移动到下一个 R
            if (currentKOffset >= innerK) {
                currentRIdx++;
                currentKOffset = 0;
                startKOffset = 0;
            }
        }

        // 3. CopyOut
        CopyOutFromAccum(accumLocal, 0, innerK);    // 将聚合的结果整体写出
        
        // 释放资源
        inputQueue_.FreeTensor(inputLocal);
        processedCount += currentTileSize;
    }
}


/**
 * @brief 通用模式：处理多层 K-R 交错的复杂情况
 * 
 * 使用标量方式处理每个元素，通过坐标转换确定输出位置
 */
__aicore__ inline void KernelReduceAll::ProcessGeneral() {
    if (myCount_ == 0) {
        return;
    }

    uint32_t tileSize = tiling_->tileSize;
    uint64_t processedCount = 0;

    uint32_t coords[REDUCE_ALL_MAX_FUSED_DIMS];

    while (processedCount < myCount_) {
        uint64_t remaining = myCount_ - processedCount;
        uint32_t currentTileSize = (remaining < tileSize) ?
                                    static_cast<uint32_t>(remaining) : tileSize;
        uint32_t currentTileSizeAligned = AlignUp(currentTileSize, BLOCK_SIZE);

        uint64_t gmOffset = myStart_ + processedCount;

        // CopyIn
        CopyIn(gmOffset, currentTileSize, currentTileSizeAligned);

        // Compute
        LocalTensor<int8_t> computeLocal = inputQueue_.DeQue<int8_t>();

        uint32_t outputSizeAligned = AlignUp(static_cast<uint32_t>(tiling_->totalOutputSize), BLOCK_SIZE);
        LocalTensor<half> accumLocal = reduceBuf_.Get<half>();

        bool useScatterWrite = (tiling_->totalOutputSize > tiling_->tileSize);

        if (!useScatterWrite) {
            Duplicate(accumLocal, static_cast<half>(1.0f), outputSizeAligned);
        }

        for (uint32_t i = 0; i < currentTileSize; ++i) {
            uint64_t globalIdx = myStart_ + processedCount + i;

            int8_t inVal = computeLocal.GetValue(i);
            half valFp16 = static_cast<half>(inVal);

            LinearToCoord(globalIdx, coords);
            uint64_t outputIdx = CoordToOutputLinear(coords);

            if (useScatterWrite) {
                // CopyOut (scatter)
                CopyOutSingle(outputIdx, inVal);
            } else {
                half accVal = accumLocal.GetValue(static_cast<uint32_t>(outputIdx));
                if ((float)valFp16 < (float)accVal) {
                    accumLocal.SetValue(static_cast<uint32_t>(outputIdx), valFp16);
                }
            }
        }

        if (!useScatterWrite) {
            // CopyOut (batch)
            CopyOutFromAccum(accumLocal, static_cast<uint32_t>(tiling_->totalOutputSize));
        }

        inputQueue_.FreeTensor(computeLocal);
        processedCount += currentTileSize;
    }
}

}  // namespace NsReduceAll

#endif  // REDUCE_ALL_H_