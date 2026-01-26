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
 * 实现基于基本块的 ReduceAll 计算：
 * 1. 每个核心处理分配的基本块
 * 2. Tile 内计算：cast int8->fp16 -> abs -> reduceMin -> cast fp16->int8
 * 3. 原子 min 写出
 * 4. 修正：Init阶段对输出内存进行全量初始化为1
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
    TBuf<QuePosition::VECCALC> reduceBuf_;    // 归约结果缓冲区

    uint32_t coreId_;
    uint32_t myBlockStart_;   // 当前核心处理的起始基本块索引
    uint32_t myBlockEnd_;     // 当前核心处理的结束基本块索引

    // Tile 内部计算辅助变量
    uint32_t tileDimCount_;                              // Tile 内的维度数
    uint32_t tileDims_[REDUCE_ALL_MAX_FUSED_DIMS];       // Tile 内各维度大小
    uint32_t tileIsReduce_[REDUCE_ALL_MAX_FUSED_DIMS];   // Tile 内各维度是否是 R 轴
    uint32_t tileStrides_[REDUCE_ALL_MAX_FUSED_DIMS];    // Tile 内各维度的 stride
    uint32_t tileOutputSize_;                            // Tile 内的输出大小（K 轴乘积）
    uint32_t tileReduceSize_;                            // Tile 内每个输出的聚合大小（R 轴乘积）

    __aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t alignment);
    __aicore__ inline void ComputeCoreRange();
    __aicore__ inline void InitBuffers();
    __aicore__ inline void InitOutput();
    __aicore__ inline void ComputeTileShape(uint32_t blocksInTile);
    __aicore__ inline uint32_t ComputeInputIndex(uint32_t kIndex, uint32_t rIndex);
    __aicore__ inline uint64_t ComputeBlockGMOffset(uint32_t blockIdx);
    __aicore__ inline uint64_t ComputeOutputOffset(uint32_t blockIdx);
    __aicore__ inline void ProcessNormal();
    __aicore__ inline void ProcessTile(uint32_t tileBlockStart, uint32_t blocksInTile);
    __aicore__ inline void ComputeReduceAll(LocalTensor<int8_t>& inputLocal,
                                            LocalTensor<half>& workLocal,
                                            LocalTensor<half>& reduceLocal,
                                            uint32_t blocksInTile,
                                            uint32_t actualTileSize);
    __aicore__ inline void WriteOutput(LocalTensor<half>& reduceLocal,
                                       uint32_t tileBlockStart,
                                       uint32_t blocksInTile);
    __aicore__ inline void ProcessAllReduce();
    __aicore__ inline void DuplicateInt8(LocalTensor<int8_t>& dst, int8_t value, uint32_t count);
};

__aicore__ inline uint32_t KernelReduceAll::AlignUp(uint32_t value, uint32_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

__aicore__ inline void KernelReduceAll::DuplicateInt8(LocalTensor<int8_t>& dst, int8_t value, uint32_t count) {
    int16_t packedValue = static_cast<int16_t>((static_cast<uint8_t>(value) << 8) | static_cast<uint8_t>(value));
    LocalTensor<int16_t> dstInt16 = dst.ReinterpretCast<int16_t>();
    uint32_t countInt16 = (count + 1) / 2;
    Duplicate(dstInt16, packedValue, countInt16);
}

__aicore__ inline void KernelReduceAll::Init(GM_ADDR selfGM, GM_ADDR outGM,
                                              const ReduceAllTilingData* tilingData) {
    tiling_ = tilingData;
    coreId_ = GetBlockIdx();

    uint64_t inputSize = tiling_->totalInputSize;
    uint64_t outputSize = tiling_->totalOutputSize;

    inputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(selfGM), inputSize);
    outputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(outGM), outputSize);

    if (tiling_->isEmptyInput) {
        return;
    }

    ComputeCoreRange();
    InitBuffers();
    
    // 关键修复：在计算开始前，所有核心均分输出内存，将其初始化为 1
    // 这是因为后续写入使用 AtomicMin，初始值必须为 1 (True)
    InitOutput();
}

__aicore__ inline void KernelReduceAll::ComputeCoreRange() {
    uint32_t totalBlocks = tiling_->totalBasicBlocks;
    uint32_t coreNum = tiling_->coreNum;

    if (coreId_ >= coreNum) {
        myBlockStart_ = 0;
        myBlockEnd_ = 0;
        return;
    }

    uint32_t blocksPerCore = tiling_->blocksPerCore;
    uint32_t largeCoreCount = tiling_->largeCoreCount;

    if (coreId_ < largeCoreCount) {
        myBlockStart_ = coreId_ * (blocksPerCore + 1);
        myBlockEnd_ = myBlockStart_ + blocksPerCore + 1;
    } else {
        myBlockStart_ = largeCoreCount * (blocksPerCore + 1) + (coreId_ - largeCoreCount) * blocksPerCore;
        myBlockEnd_ = myBlockStart_ + blocksPerCore;
    }
}

__aicore__ inline void KernelReduceAll::InitBuffers() {
    uint32_t tileSizeAligned = tiling_->tileSizeAligned;
    // 注意：tileOutputSizeAligned 通常比 tileSizeAligned 小得多
    uint32_t tileOutputSizeAligned = AlignUp(tiling_->tileInnerK, BLOCK_SIZE);

    pipe_.InitBuffer(inputQueue_, BUFFER_NUM, tileSizeAligned);
    pipe_.InitBuffer(outputQueue_, BUFFER_NUM, tileOutputSizeAligned);

    uint32_t workBufSize = tileSizeAligned * sizeof(half);
    pipe_.InitBuffer(workBuf_, workBufSize);

    uint32_t reduceBufSize = tileOutputSizeAligned * sizeof(half);
    pipe_.InitBuffer(reduceBuf_, reduceBufSize);
}

__aicore__ inline void KernelReduceAll::InitOutput() {
    uint64_t totalOutputSize = tiling_->totalOutputSize;
    uint32_t coreNum = tiling_->coreNum;
    
    // 1. 计算当前核心负责初始化的输出范围
    if (coreId_ >= coreNum || totalOutputSize == 0) {
        // 即使不处理数据，也要参与 SyncAll，防止死锁（如果 SyncAll 是全局屏障）
        // 但 AscendC 的 SyncAll 通常是 Block 内同步，这里假设是多核同步语义需求
        // 如果是 Kernel 级 Sync，需要所有 Block 都在。
        // 简单起见，这里非活跃核心直接等待或退出（取决于调用方逻辑，通常 SyncAll 只在活跃核心间有效或需要全部核心）
        // 为安全起见，这里仅对负责输出的核心进行处理，最后统一同步
    }
    
    uint64_t elementsPerCore = totalOutputSize / coreNum;
    uint64_t remainder = totalOutputSize % coreNum;
    
    uint64_t myOutputStart = 0;
    uint64_t myOutputCount = 0;

    if (coreId_ < coreNum) {
        if (coreId_ < remainder) {
            myOutputStart = coreId_ * (elementsPerCore + 1);
            myOutputCount = elementsPerCore + 1;
        } else {
            myOutputStart = remainder * (elementsPerCore + 1) + 
                            (coreId_ - remainder) * elementsPerCore;
            myOutputCount = elementsPerCore;
        }
    }
    
    if (myOutputCount > 0) {
        // 2. 分块初始化
        // 必须使用 inputQueue_，因为它的大小是 tileSizeAligned (大块)。
        // outputQueue_ 的大小是 tileOutputSizeAligned (可能很小)，如果用 tileSize 步长去申请会失败。
        uint32_t tileSize = tiling_->tileSize; 
        uint64_t processedCount = 0;
        
        while (processedCount < myOutputCount) {
            uint64_t remaining = myOutputCount - processedCount;
            uint32_t currentTileSize = (remaining < tileSize) ? 
                                        static_cast<uint32_t>(remaining) : tileSize;
            uint32_t currentTileSizeAligned = AlignUp(currentTileSize, BLOCK_SIZE);
            
            uint64_t gmOffset = myOutputStart + processedCount;
            
            // 借用 inputQueue_ 进行初始化
            LocalTensor<int8_t> initLocal = inputQueue_.AllocTensor<int8_t>();
            
            // 填充为 1
            DuplicateInt8(initLocal, static_cast<int8_t>(1), currentTileSizeAligned);
            inputQueue_.EnQue(initLocal);
            
            LocalTensor<int8_t> initData = inputQueue_.DeQue<int8_t>();
            
            // 使用 DataCopyPad 精确写入 GM
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = currentTileSize;
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            
            DataCopyPad(outputGM_[gmOffset], initData, copyParams);
            
            inputQueue_.FreeTensor(initData);
            processedCount += currentTileSize;
        }
    }
    
    // 3. 全局同步，确保所有核心都完成了初始化，之后才能开始 Process 中的 AtomicMin
    SyncAll();
}

/**
 * @brief 根据 blocksInTile 计算 Tile 内部的 shape 结构
 */
__aicore__ inline void KernelReduceAll::ComputeTileShape(uint32_t blocksInTile) {
    uint32_t splitAxisIndex = tiling_->splitAxisIndex;
    uint32_t fusedDimCount = tiling_->fusedDimCount;
    
    tileDimCount_ = 0;
    tileOutputSize_ = 1;
    tileReduceSize_ = 1;
    
    // 如果有切分，先添加切分轴的部分维度
    if (splitAxisIndex < fusedDimCount && blocksInTile > 1) {
        tileDims_[tileDimCount_] = blocksInTile;
        tileIsReduce_[tileDimCount_] = tiling_->splitAxisIsReduce;
        tileDimCount_++;
        
        if (tiling_->splitAxisIsReduce) {
            tileReduceSize_ *= blocksInTile;
        } else {
            tileOutputSize_ *= blocksInTile;
        }
    }
    
    // 添加基本块内的所有维度（从最外层到最内层，即从 splitAxisIndex-1 到 0）
    for (int32_t i = static_cast<int32_t>(splitAxisIndex) - 1; i >= 0; --i) {
        uint32_t idx = static_cast<uint32_t>(i);
        tileDims_[tileDimCount_] = tiling_->fusedDims[idx];
        tileIsReduce_[tileDimCount_] = tiling_->fusedAxes[idx];
        
        if (tiling_->fusedAxes[idx]) {
            tileReduceSize_ *= tiling_->fusedDims[idx];
        } else {
            tileOutputSize_ *= tiling_->fusedDims[idx];
        }
        tileDimCount_++;
    }
    
    // 如果 tile 只包含一个基本块且没有切分轴维度
    if (tileDimCount_ == 0) {
        tileDims_[0] = 1;
        tileIsReduce_[0] = 0;
        tileDimCount_ = 1;
        tileOutputSize_ = 1;
        tileReduceSize_ = 1;
    }
    
    // 计算 strides（从右到左，最右边 stride = 1）
    uint32_t stride = 1;
    for (int32_t i = static_cast<int32_t>(tileDimCount_) - 1; i >= 0; --i) {
        tileStrides_[i] = stride;
        stride *= tileDims_[i];
    }
}

/**
 * @brief 根据 K 索引和 R 索引计算在 Tile 数据中的线性偏移
 */
__aicore__ inline uint32_t KernelReduceAll::ComputeInputIndex(uint32_t kIndex, uint32_t rIndex) {
    uint32_t inputIndex = 0;
    uint32_t kRemaining = kIndex;
    uint32_t rRemaining = rIndex;
    
    uint32_t kDivisor = tileOutputSize_;
    uint32_t rDivisor = tileReduceSize_;
    
    for (uint32_t d = 0; d < tileDimCount_; ++d) {
        uint32_t dimSize = tileDims_[d];
        uint32_t coord;
        
        if (tileIsReduce_[d]) {
            rDivisor /= dimSize;
            coord = (rDivisor > 0) ? (rRemaining / rDivisor) : rRemaining;
            rRemaining = (rDivisor > 0) ? (rRemaining % rDivisor) : 0;
        } else {
            kDivisor /= dimSize;
            coord = (kDivisor > 0) ? (kRemaining / kDivisor) : kRemaining;
            kRemaining = (kDivisor > 0) ? (kRemaining % kDivisor) : 0;
        }
        
        inputIndex += coord * tileStrides_[d];
    }
    
    return inputIndex;
}

__aicore__ inline uint64_t KernelReduceAll::ComputeBlockGMOffset(uint32_t blockIdx) {
    return static_cast<uint64_t>(blockIdx) * tiling_->basicBlockSize;
}

__aicore__ inline uint64_t KernelReduceAll::ComputeOutputOffset(uint32_t blockIdx) {
    uint64_t outputOffset = 0;
    uint32_t remaining = blockIdx;

    for (uint32_t i = 0; i < tiling_->numOuterKAxes; ++i) {
        uint32_t coord = (remaining / tiling_->outerKDivisors[i]) % tiling_->outerKModulos[i];
        outputOffset += static_cast<uint64_t>(coord) * tiling_->outerKStrides[i];
    }

    return outputOffset * tiling_->innerK;
}

__aicore__ inline void KernelReduceAll::Process() {
    if (tiling_->isEmptyInput) {
        if (coreId_ == 0 && tiling_->isAllReduce) {
            LocalTensor<int8_t> outLocal = outputQueue_.AllocTensor<int8_t>();
            DuplicateInt8(outLocal, static_cast<int8_t>(1), BLOCK_SIZE);
            outputQueue_.EnQue(outLocal);

            LocalTensor<int8_t> outData = outputQueue_.DeQue<int8_t>();
            
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = 1;  // 只写1个字节
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(outputGM_[0], outData, copyParams);
            
            outputQueue_.FreeTensor(outData);
        }
        return;
    }

    if (tiling_->isAllReduce) {
        ProcessAllReduce();
    } else {
        ProcessNormal();
    }
}

__aicore__ inline void KernelReduceAll::ProcessNormal() {
    if (myBlockStart_ >= myBlockEnd_) {
        return;
    }

    uint32_t blocksPerTile = tiling_->blocksPerTile;
    uint32_t blockIdx = myBlockStart_;

    while (blockIdx < myBlockEnd_) {
        uint32_t remainingBlocks = myBlockEnd_ - blockIdx;
        uint32_t blocksInTile = (remainingBlocks < blocksPerTile) ? remainingBlocks : blocksPerTile;

        ProcessTile(blockIdx, blocksInTile);
        blockIdx += blocksInTile;
    }
}

__aicore__ inline void KernelReduceAll::ProcessTile(uint32_t tileBlockStart, uint32_t blocksInTile) {
    // 计算实际数据大小和对齐后大小
    uint32_t actualTileSize = blocksInTile * tiling_->basicBlockSize;
    uint32_t tileSizeAligned = AlignUp(actualTileSize, BLOCK_SIZE);

    uint64_t gmOffset = ComputeBlockGMOffset(tileBlockStart);

    LocalTensor<int8_t> inputLocal = inputQueue_.AllocTensor<int8_t>();
    
    // 使用 DataCopyPad 精确读取，自动填充对齐部分
    DataCopyExtParams readParams;
    readParams.blockCount = 1;
    readParams.blockLen = actualTileSize;  // 精确字节数
    readParams.srcStride = 0;
    readParams.dstStride = 0;
    
    DataCopyPadExtParams<int8_t> padParams;
    padParams.isPad = true;
    padParams.leftPadding = 0;
    padParams.rightPadding = tileSizeAligned - actualTileSize;
    padParams.paddingValue = 1;  // 填充1（True），不影响 min 结果
    
    DataCopyPad(inputLocal, inputGM_[gmOffset], readParams, padParams);
    inputQueue_.EnQue(inputLocal);

    LocalTensor<int8_t> computeLocal = inputQueue_.DeQue<int8_t>();

    LocalTensor<half> workLocal = workBuf_.Get<half>();
    LocalTensor<half> reduceLocal = reduceBuf_.Get<half>();

    // 传入实际大小进行计算
    ComputeReduceAll(computeLocal, workLocal, reduceLocal, blocksInTile, actualTileSize);

    WriteOutput(reduceLocal, tileBlockStart, blocksInTile);

    inputQueue_.FreeTensor(computeLocal);
}

__aicore__ inline void KernelReduceAll::ComputeReduceAll(LocalTensor<int8_t>& inputLocal,
                                                          LocalTensor<half>& workLocal,
                                                          LocalTensor<half>& reduceLocal,
                                                          uint32_t blocksInTile,
                                                          uint32_t actualTileSize) {
    // 计算当前 Tile 的 shape 结构
    ComputeTileShape(blocksInTile);
    
    uint32_t tileSizeAligned = AlignUp(actualTileSize, BLOCK_SIZE);
    uint32_t outputSizeAligned = AlignUp(tileOutputSize_, BLOCK_SIZE);

    // 初始化归约结果为 1.0（True）
    Duplicate(reduceLocal, static_cast<half>(1.0f), outputSizeAligned);

    // Cast int8 -> fp16（使用对齐大小，因为向量操作需要对齐）
    Cast(workLocal, inputLocal, RoundMode::CAST_NONE, tileSizeAligned);

    // Abs（处理可能的负数，确保 0 表示 False，非零表示 True）
    Abs(workLocal, workLocal, tileSizeAligned);

    // 对每个输出位置进行归约（使用精确的坐标计算）
    for (uint32_t k = 0; k < tileOutputSize_; ++k) {
        half minVal = static_cast<half>(1.0f);
        
        // 遍历该输出位置对应的所有 R 维度元素
        for (uint32_t r = 0; r < tileReduceSize_; ++r) {
            uint32_t inputIdx = ComputeInputIndex(k, r);
            
            // 确保索引在实际数据范围内
            if (inputIdx < actualTileSize) {
                half val = workLocal.GetValue(inputIdx);
                
                if ((float)val < (float)minVal) {
                    minVal = val;
                    if ((float)minVal == 0.0f) {
                        break;  // 已经找到 False，提前退出
                    }
                }
            }
        }
        
        reduceLocal.SetValue(k, minVal);
    }
}

__aicore__ inline void KernelReduceAll::WriteOutput(LocalTensor<half>& reduceLocal,
                                                     uint32_t tileBlockStart,
                                                     uint32_t blocksInTile) {
    uint32_t outputSizeAligned = AlignUp(tileOutputSize_, BLOCK_SIZE);

    LocalTensor<int8_t> outLocal = outputQueue_.AllocTensor<int8_t>();

    // Cast fp16 -> int8
    Cast(outLocal, reduceLocal, RoundMode::CAST_ROUND, outputSizeAligned);

    outputQueue_.EnQue(outLocal);

    LocalTensor<int8_t> outData = outputQueue_.DeQue<int8_t>();

    // 计算输出偏移
    uint64_t outputOffset = ComputeOutputOffset(tileBlockStart);

    // 使用 DataCopyPad 精确写入，配合原子 min 操作
    DataCopyExtParams writeParams;
    writeParams.blockCount = 1;
    writeParams.blockLen = tileOutputSize_;  // 精确写入实际输出大小
    writeParams.srcStride = 0;
    writeParams.dstStride = 0;

    SetAtomicMin<int8_t>();
    DataCopyPad(outputGM_[outputOffset], outData, writeParams);
    SetAtomicNone();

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

        uint64_t gmOffset = myStart + processedCount;

        LocalTensor<int8_t> inputLocal = inputQueue_.AllocTensor<int8_t>();
        
        // 使用 DataCopyPad 精确读取
        DataCopyExtParams readParams;
        readParams.blockCount = 1;
        readParams.blockLen = currentTileSize;  // 精确字节数
        readParams.srcStride = 0;
        readParams.dstStride = 0;
        
        DataCopyPadExtParams<int8_t> padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = currentTileSizeAligned - currentTileSize;
        padParams.paddingValue = 1;  // 填充1（True）
        
        DataCopyPad(inputLocal, inputGM_[gmOffset], readParams, padParams);
        inputQueue_.EnQue(inputLocal);

        LocalTensor<int8_t> computeLocal = inputQueue_.DeQue<int8_t>();

        // 只遍历实际数据大小
        for (uint32_t i = 0; i < currentTileSize && localMin != 0; ++i) {
            int8_t val = computeLocal.GetValue(i);
            if (val < localMin) {
                localMin = val;
                if (localMin == 0) {
                    break;
                }
            }
        }

        inputQueue_.FreeTensor(computeLocal);
        processedCount += currentTileSize;
    }

    LocalTensor<int8_t> resultBuffer = outputQueue_.AllocTensor<int8_t>();
    DuplicateInt8(resultBuffer, localMin, BLOCK_SIZE);
    outputQueue_.EnQue(resultBuffer);

    LocalTensor<int8_t> outData = outputQueue_.DeQue<int8_t>();

    // 精确写入1个字节
    DataCopyExtParams writeParams;
    writeParams.blockCount = 1;
    writeParams.blockLen = 1;
    writeParams.srcStride = 0;
    writeParams.dstStride = 0;

    SetAtomicMin<int8_t>();
    DataCopyPad(outputGM_[0], outData, writeParams);
    SetAtomicNone();

    outputQueue_.FreeTensor(outData);
}

}  // namespace NsReduceAll

#endif  // REDUCE_ALL_H_