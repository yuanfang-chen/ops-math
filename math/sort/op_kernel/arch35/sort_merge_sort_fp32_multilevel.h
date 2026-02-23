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
 * \file sort_merge_sort_fp32_multilevel.h
 * \brief FP32多级归并排序实现
 * \details 专门针对FP32数据类型的多级归并排序优化实现，支持大规模数据的并行排序
 *          算法流程：
 *          1. 阶段一（单核局部分块排序）：每个AICore独立排序自己负责的数据块
 *          2. 阶段二（多核归并）：多轮4路归并，将多个有序列表合并为更少的有序列表
 *          3. 阶段三（最终归并输出）：最后一次归并，同时提取值和索引并写回GM
 */

#ifndef MERGE_SORT_FP32_MULTI_LEVEL_H
#define MERGE_SORT_FP32_MULTI_LEVEL_H

#include <cmath>
#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "util_type_simd.h"

using namespace AscendC;

// ============================================================================
// FP32专用常量定义
// ============================================================================

constexpr uint32_t FP32_BYTES = 4;           // FP32 数据类型字节数
constexpr uint32_t FP32_BLOCK_UB = 8;        // UB 块对齐单位：32 bytes / 4 bytes = 8
constexpr int32_t FP32_SIGN_BIT_FLIP = 0x80000000;  // 符号位翻转掩码，用于降序转升序
constexpr uint32_t FP32_MERGE_MAX_LISTS = 4; // 多路归并的最大列表数（4路归并）
constexpr uint32_t FP32_DEAL_NUM_ONCE = 32;  // Sort API 单次处理元素数
constexpr uint32_t FP32_ALIGN_SIZE = 256;    // 对齐大小

/**
 * @brief FP32多级归并排序结构体
 * @tparam IS_DESCEND 是否降序排序（true=降序，false=升序）
 * @tparam INDEX_TYPE 索引类型（uint32_t 或 int64_t）
 *
 * @note 算法核心思想：
 * 1. 先将数据分块，每块由一个AICore使用vbs sort进行局部排序
 * 2. 然后使用多轮4路归并（MrgSort）将多个有序块合并
 * 3. 利用双缓冲workspace避免数据拷贝，通过交换输入输出buffer实现交替归并
 */
template <bool IS_DESCEND, typename INDEX_TYPE>
struct MergeSortFp32MultiLevel {
    // ============================================================================
    // 构造函数与主流程
    // ============================================================================
    
    __aicore__ inline MergeSortFp32MultiLevel() {}
    
    /**
     * @brief 初始化函数
     * @param inputValue GM输入数据地址
     * @param value GM输出排序后数值地址
     * @param indices GM输出排序后索引地址
     * @param workSpace GM workspace地址（双缓冲，用于多级归并）
     * @param tilingData Tiling数据指针，包含分块策略参数
     * @param pipe TPipe指针，用于管理UB内存
     *
     * @note Workspace布局：
     * - workspace[0]: 第一块buffer，用于存储排序中间结果
     * - workspace[1]: 第二块buffer，与workspace[0]交替作为输入/输出
     * - 每个buffer大小 = AlignToBlock(lastAxisNum) * 8 bytes
     */
    __aicore__ inline void Init(GM_ADDR inputValue, GM_ADDR value, GM_ADDR indices, 
        GM_ADDR workSpace, const SortRegBaseTilingData* tilingData, TPipe* pipe);
    
    /**
     * @brief 主处理函数，编排三阶段排序流程
     * @details
     * 阶段一：单核局部分块排序（SortInSingleCore）
     *        - 每个AICore读取自己负责的数据块
     *        - 使用vbs sort进行局部排序
     *        - 结果写入workspace[0]
     *
     * 阶段二：多核归并排序（SortInMultiCore）
     *        - 多轮4路归并，每轮将listNum个列表归并为 ceil(listNum/4) 个
     *        - 使用双缓冲workspace，交替作为输入输出
     *        - 直到剩余列表数 <= 4
     *
     * 阶段三：最终归并和输出（FinalSortAndCopy）
     *        - 最后一次4路归并
     *        - 使用Extract提取值和索引
     *        - 写回GM输出
     */
    __aicore__ inline void Process();
    
    // ============================================================================
    // 阶段一：单核局部分块排序
    // ============================================================================
    
    /**
     * @brief 单核局部分块排序
     * @param tileNum 当前core处理的元素数量
     * @param offsetPerCore 当前core在GM中的偏移量
     * @details
     * 处理流程：
     * 1. CopyInData: 从GM读取数据到UB，填充默认值（升序=NaN，降序=-INF）
     * 2. InitIndexLocal: 初始化索引（0, 1, 2, ...）
     * 3. DoLocalSort: 执行vbs sort排序
     * 4. CopyOutWorkSpace: 将排序结果写入workspace
     */
    __aicore__ inline void SortInSingleCore(uint32_t tileNum, int64_t offsetPerCore);
    
    /**
     * @brief 从GM拷贝输入数据到UB
     * @param tileNum 需要拷贝的元素数量
     * @param offsetPerCore 在GM中的偏移
     * @details
     * - 使用Duplicate填充默认值，确保UB中无效数据有确定值
     * - 使用DataCopyPad进行拷贝，支持padding
     * - 升序填充NaN（确保排到最后），降序填充-INF（确保排到最后）
     */
    __aicore__ inline void CopyInData(uint32_t tileNum, int64_t offsetPerCore);
    
    /**
     * @brief 初始化局部索引
     * @param tileNum 元素数量
     * @param sortedValueIndexLocal UB索引缓冲区
     * @param offsetPerCore GM偏移，用于计算全局索引
     * @details 使用ArithProgression生成递增序列：offsetPerCore, offsetPerCore+1, ...
     */
    __aicore__ inline void InitIndexLocal(uint32_t tileNum, LocalTensor<uint32_t> sortedValueIndexLocal, 
        int64_t offsetPerCore);
    
    /**
     * @brief 执行局部排序（vbs sort）
     * @param tileNum 元素数量
     * @param inputLocal 输入数据UB
     * @param sortedValueLocal 输出排序后数据UB
     * @param sortedValueIndexLocal 输出排序后索引UB
     * @details
     * - 降序时先翻转符号位（FlipSignBit），将降序转为升序处理
     * - 使用Concat将数据打包为vbs sort所需格式
     * - 调用AscendC::Sort执行排序
     * - vbs sort原理：向量位序排序（Vector Bitonic Sort），时间复杂度O(nlog²n)
     */
    __aicore__ inline void DoLocalSort(uint32_t tileNum, LocalTensor<float> inputLocal, 
        LocalTensor<float> sortedValueLocal, LocalTensor<uint32_t> sortedValueIndexLocal);
    
    /**
     * @brief 翻转FP32符号位，用于降序转升序
     * @param xLocal 数据UB
     * @param aglinTileNum 对齐后的元素数量
     * @details
     * IEEE 754 FP32符号位在第31位（最高位）
     * - 正数：符号位=0，异或0x80000000后变为负数
     * - 负数：符号位=1，异或0x80000000后变为正数
     * 这样翻转后，原来的降序关系就变成了升序关系
     */
    __aicore__ inline void FlipSignBit(LocalTensor<float> xLocal, uint32_t aglinTileNum);
    
    /**
     * @brief 将局部队序结果写出到workspace
     * @param tileNum 元素数量
     * @param offsetPerCore 偏移量
     * @param sortedValueLocal 排序后的数据UB
     * @details 写出时进行8字节对齐，保证后续归并的内存访问效率
     */
    __aicore__ inline void CopyOutWorkSpace(uint32_t tileNum, int64_t offsetPerCore, 
        LocalTensor<float> sortedValueLocal);
    
    // ============================================================================
    // 阶段二：多核归并排序
    // ============================================================================
    
    /**
     * @brief 多核归并排序主函数
     * @details
     * 执行流程：
     * 1. MultiCoreInit: 初始化归并参数（列表数、偏移、剩余元素等）
     * 2. 循环直到所有元素处理完毕：
     *    - CopyInMultiCore: 从workspace读取最多4个列表的数据到UB
     *    - UpdateMrgParam: 更新归并参数（有效列表数、validBit等）
     *    - DealingMergeSort: 执行4路归并（MrgSort）
     *    - UpdateSortInfo: 更新各列表的偏移和剩余元素数
     *    - CopyOutMultiCore: 将归并结果写回workspace
     * 3. ClearCache: 清理状态，为下一轮做准备
     */
    __aicore__ inline void SortInMultiCore();
    
    /**
     * @brief 多核归并阶段：从workspace读取数据到UB
     * @details
     * - 最多同时读取4个列表（FP32_MERGE_MAX_LISTS）
     * - 每个列表读取onceMaxElements_个元素（受UB大小限制）
     * - 记录实际读取的长度到elementCountList_和dealLengths_
     */
    __aicore__ inline void CopyInMultiCore();
    
    /**
     * @brief 执行多路归并（MrgSort）
     * @details
     * MrgSort是AscendC提供的多路归并API，特点：
     * - 支持2/3/4路归并
     * - 使用validBitTail_标记哪些输入有效
     * - 输出到sortTempBuffer，同时更新listSortedNums_（实际归并的元素数）
     */
    __aicore__ inline void DealingMergeSort();
    
    /**
     * @brief 更新归并状态
     * @details
     * 根据本次归并的结果，更新：
     * - listRemainElements_: 各列表剩余未归并元素数
     * - offsets_: 各列表在workspace中的偏移
     * - allRemainElements_: 总共剩余元素数
     * - curLoopSortedNum_: 本次归并的元素数
     */
    __aicore__ inline void UpdateSortInfo();
    
    /**
     * @brief 将归并结果写回workspace
     * @details 写到workspaceOutput_的outOffset_位置，然后更新outOffset_
     */
    __aicore__ inline void CopyOutMultiCore();
    
    // ============================================================================
    // 阶段三：最终归并和输出
    // ============================================================================
    
    /**
     * @brief 最终归并和输出
     * @details
     * 与SortInMultiCore类似，但：
     * - 仅由block 0执行（单核执行）
     * - 使用Extract提取排序后的值和索引
     * - 直接写回GM输出，不再使用workspace
     */
    __aicore__ inline void FinalSortAndCopy();
    
    /**
     * @brief 初始化最终归并参数
     * @details 设置各列表的初始偏移和剩余元素数
     */
    __aicore__ inline void FinalSortInit();
    
    /**
     * @brief 提取归并结果并写回GM
     * @details
     * 执行流程：
     * 1. 使用Extract从归并结果中提取值和索引
     * 2. 如果是升序，恢复符号位（因为之前翻转过）
     * 3. 将值写回outValueGm_
     * 4. 将索引导出并写回outIndexGm_（支持int32和int64两种类型）
     */
    __aicore__ inline void ExtractAndCopyOut();
    
    // ============================================================================
    // 辅助函数
    // ============================================================================
    
    /**
     * @brief 初始化多核归并参数
     * @details
     * 计算当前block负责的4个（或更少）列表：
     * - listRemainElements_: 各列表剩余元素数
     * - offsets_: 各列表在workspaceInput_中的偏移
     * - allRemainElements_: 当前block需要处理的总元素数
     * - outOffset_: 输出到workspaceOutput_的偏移
     */
    __aicore__ inline void MultiCoreInit();
    
    /**
     * @brief 更新MrgSort参数（validBitTail_）
     * @details
     * validBitTail_是4位掩码，标记哪些输入列表有效：
     * - 0b0001: 只有列表0有效（1路，实际是拷贝）
     * - 0b0011: 列表0和1有效（2路归并）
     * - 0b0111: 列表0、1、2有效（3路归并）
     * - 0b1111: 全部4个列表有效（4路归并）
     */
    __aicore__ inline void UpdateMrgParam();
    
    /**
     * @brief 清理归并状态缓存
     * @details 重置各状态变量为0，为下一轮归并做准备
     */
    __aicore__ inline void ClearCache();
    
    // ============================================================================
    // 对齐计算工具函数
    // ============================================================================
    
    /**
     * @brief 将元素数对齐到FP32_BLOCK_UB（8）的倍数
     * @param elementNum 原始元素数
     * @return 对齐后的元素数
     * @details 
     */
    __aicore__ inline uint32_t AlignToBlock(uint32_t elementNum);
    
    /**
     * @brief 获取排序长度（对齐后）
     * @param elementNum 元素数
     * @return 对齐后的长度
     */
    __aicore__ inline uint32_t GetSortLen(uint32_t elementNum);
    
    /**
     * @brief 获取排序偏移（对齐后）
     * @param offset 原始偏移
     * @return 对齐后的偏移
     */
    __aicore__ inline uint32_t GetSortOffset(uint32_t offset);

public:
    // ============================================================================
    // UB队列（用于管理UB内存的申请和释放）
    // ============================================================================
    
    TQue<QuePosition::VECIN, 1> inputQueue_;     // 输入数据队列
    TQue<QuePosition::VECOUT, 1> outValueQueue_; // 输出值队列
    TQue<QuePosition::VECOUT, 1> outIndexQueue_; // 输出索引队列
    TQue<QuePosition::VECOUT, 1> sortedQueue_;   // 排序结果队列
    TQue<QuePosition::VECIN, 1> copyInQueue_;    // 拷贝输入队列
    TQue<QuePosition::VECOUT, 1> castValueQueue_; // 值转换队列
    TQue<QuePosition::VECOUT, 1> castIndexQueue_; // 索引转换队列
    
    // ============================================================================
    // GM访问器（用于访问全局内存）
    // ============================================================================
    
    GlobalTensor<float> inputValueGm_;       // 输入数值GM
    GlobalTensor<float> outValueGm_;         // 输出排序后数值GM
    GlobalTensor<INDEX_TYPE> outIndexGm_;    // 输出排序后索引GM
    GlobalTensor<float> workspaceGm_[2];     // 双缓冲workspace GM
    GlobalTensor<float> workspaceInput_;     // 当前轮次的输入workspace
    GlobalTensor<float> workspaceOutput_;    // 当前轮次的输出workspace
    
    // ============================================================================
    // UB缓冲区（通过TPipe分配的UB内存）
    // ============================================================================
    
    TBuf<QuePosition::VECCALC> sortedValueUb_;      // 排序后数值UB
    TBuf<QuePosition::VECCALC> sortedValueIndexUb_; // 排序后索引UB
    TBuf<QuePosition::VECCALC> concatTempBuf_;      // Concat临时缓冲区
    TBuf<QuePosition::VECCALC> sortTempBuf_;        // Sort临时缓冲区
    TBuf<QuePosition::VECCALC> inputValueTempBuf_;  // 输入数值临时缓冲区
    
    // ============================================================================
    // 运行时上下文和Tiling参数
    // ============================================================================
    
    TPipe *pipe_;                    // TPipe指针
    uint32_t blockIdx_ = 0;          // 当前block索引
    
    // GM基地址保存（用于batch偏移计算）
    uint64_t outValueBaseAddr_ = 0;      // 输出值GM基地址
    uint64_t outIndexBaseAddr_ = 0;      // 输出索引GM基地址
    
    // Tiling参数（由host侧计算传入）
    uint32_t numTileData_ = 0;       // 每个core每轮处理的元素数
    uint32_t outputLastDimValue_ = 0; // 排序轴总元素数
    uint32_t frontCoreNum_ = 0;      // 第一阶段使用的core数
    uint32_t onceMaxElements_ = 0;   // 多路归并时每路最大处理元素数（受UB限制）
    uint32_t vfLenFp32_ = 0;         // 向量寄存器长度（FP32个数）
    uint32_t blockUbSize_ = 32;      // UB块大小（字节），默认32字节，从硬件获取实际值
    
    // ============================================================================
    // 多级归并状态变量
    // ============================================================================
    
    int64_t listNum_ = 0;            // 当前待归并的列表数量
    int64_t remainListNum_ = 0;      // 当前有效的输入列表数（<=4）
    int64_t outOffset_ = 0;          // 当前输出到workspace的偏移
    int64_t offsets_[FP32_MERGE_MAX_LISTS] = {0};           // 各输入列表在workspace中的偏移
    int64_t listRemainElements_[FP32_MERGE_MAX_LISTS] = {0}; // 各列表剩余未归并元素数
    int64_t dealLengths_[FP32_MERGE_MAX_LISTS] = {0};       // 本次处理的各列表元素数
    int64_t allRemainElements_ = 0;  // 总共剩余未归并元素数
    int64_t curLoopSortedNum_ = 0;   // 本次归并处理的元素数
    uint16_t elementCountList_[FP32_MERGE_MAX_LISTS] = {0}; // 传给MrgSort的各列表长度
    uint16_t validBitTail_ = 0;      // MrgSort有效列表掩码
    uint32_t listSortedNums_[FP32_MERGE_MAX_LISTS] = {0};   // MrgSort返回的实际归并元素数
    uint32_t workSpaceFlag_ = 0;     // 双缓冲切换标志（0或1）
    
    // 当前每列表处理的元素数（用于计算tail）
    int64_t currentElements_ = 0;    // 普通列表的元素数
    int64_t currentTailElements_ = 0; // 最后一个列表的元素数（可能不满）
    
    // ============================================================================
    // Batch 处理相关变量（支持多批次并行）
    // ============================================================================
    int64_t batchNum_ = 0;              // 总 batch 数（unsortedDimNum）
    uint32_t parallelBatch_ = 0;        // 每轮并行处理的 batch 数
    uint32_t waveNum_ = 0;              // 总共需要多少轮
    uint32_t corePerBatch_ = 0;         // 每 batch 需要的 core 数
    uint32_t singleBatchWorkspaceSize_ = 0; // 每个 batch 的 workspace 大小（float 为单位）
    int64_t currentBatchBaseOffset_ = 0; // 当前 batch 在 GM 中的基地址偏移
    uint64_t workspaceBaseAddr_ = 0;     // workspace 基地址（用于 batch 间偏移计算）
};

//============================ 实现部分 ============================//

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline uint32_t MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::AlignToBlock(uint32_t elementNum)
{
    // 使用实际的 blockUbSize 计算对齐（FP32元素个数）
    uint32_t blockElemNum = blockUbSize_ / FP32_BYTES;
    if (blockElemNum == 0) {
        blockElemNum = FP32_BLOCK_UB;  // 回退到默认值
    }
    return (elementNum + blockElemNum - 1) / blockElemNum * blockElemNum;
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline uint32_t MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::GetSortLen(uint32_t elementNum)
{
    return AlignToBlock(elementNum);
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline uint32_t MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::GetSortOffset(uint32_t offset)
{
    return AlignToBlock(offset);
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::Init(
    GM_ADDR inputValue, GM_ADDR value, GM_ADDR indices, GM_ADDR workSpace, 
    const SortRegBaseTilingData* tilingData, TPipe* pipe)
{
    blockIdx_ = GetBlockIdx();
    pipe_ = pipe;
    outputLastDimValue_ = tilingData->lastAxisNum;  // 使用 lastAxisNum 获取排序轴总元素数
    numTileData_ = tilingData->numTileDataSize;
    frontCoreNum_ = tilingData->lastDimNeedCore;
    onceMaxElements_ = tilingData->keyParams0 / FP32_DEAL_NUM_ONCE * FP32_DEAL_NUM_ONCE;
    vfLenFp32_ = Ops::Base::GetVRegSize() / FP32_BYTES;
    blockUbSize_ = Ops::Base::GetUbBlockSize();
    
    // Batch 处理参数（新增）
    batchNum_ = tilingData->unsortedDimNum;          // 总 batch 数
    parallelBatch_ = tilingData->unsortedDimParallel; // 每轮并行处理的 batch 数
    waveNum_ = tilingData->sortLoopTimes;             // 总共需要多少轮
    corePerBatch_ = frontCoreNum_;                    // 每 batch 需要的 core 数
    
    // 设置GM访问器
    inputValueGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputValue));
    outValueGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(value));
    outIndexGm_.SetGlobalBuffer(reinterpret_cast<__gm__ INDEX_TYPE*>(indices));
    
    // 保存 GM 基地址用于 batch 偏移计算
    outValueBaseAddr_ = reinterpret_cast<uint64_t>(value);
    outIndexBaseAddr_ = reinterpret_cast<uint64_t>(indices);
    
    // 设置workspace（双缓冲）
    // 每个batch的workspace：AlignToBlock(sortAxisNum) * 8 bytes / sizeof(float)
    uint32_t sortBufferSize = 8;  // Sort API需要8字节对齐
    singleBatchWorkspaceSize_ = GetSortLen(outputLastDimValue_) * sortBufferSize / sizeof(float);
    
    // 保存 workspace 基地址用于后续 batch 偏移计算
    workspaceBaseAddr_ = reinterpret_cast<uint64_t>(workSpace);
    
    // 调试信息
    printf("[DEBUG Init] blockIdx=%u, outputLastDimValue_=%u, numTileData_=%u, frontCoreNum_=%u\n", 
           blockIdx_, outputLastDimValue_, numTileData_, frontCoreNum_);
    printf("[DEBUG Init] onceMaxElements_=%u, blockUbSize_=%u, GetSortLen(2645)=%u\n", 
           onceMaxElements_, blockUbSize_, GetSortLen(2645));
    printf("[DEBUG Init] singleBatchWorkspaceSize_=%u\n", singleBatchWorkspaceSize_);
    
    // workspace 总大小 = 单个batch大小 * 并行batch数
    // tiling侧已分配足够的空间，这里只设置当前block使用的batch的workspace
    workspaceGm_[0].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workSpace), singleBatchWorkspaceSize_);
    workspaceGm_[1].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workSpace) + singleBatchWorkspaceSize_, singleBatchWorkspaceSize_);
    
    // 计算对齐大小
    uint32_t tailNum = outputLastDimValue_ - (frontCoreNum_ - 1) * numTileData_;
    uint32_t alignTile = AlignToBlock(tailNum);
    
    // 初始化UB缓冲区
    pipe_->InitBuffer(inputQueue_, 1, alignTile * sizeof(float));
    pipe_->InitBuffer(sortedValueUb_, alignTile * sortBufferSize);
    pipe_->InitBuffer(sortedValueIndexUb_, alignTile * sizeof(uint32_t));
    pipe_->InitBuffer(concatTempBuf_, alignTile * sortBufferSize);
    pipe_->InitBuffer(sortTempBuf_, alignTile * sortBufferSize);
    pipe_->InitBuffer(inputValueTempBuf_, alignTile * sizeof(float));
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::Process()
{
    // 计算当前 block 在 batch 内的位置
    uint32_t localCoreIdx = blockIdx_ % corePerBatch_;  // 当前 block 在 batch 内的 core 索引
    uint32_t batchInWaveIdx = blockIdx_ / corePerBatch_; // 当前 block 负责处理 batch 波次内的第几个 batch
    
    // 外层循环：处理多轮（wave）batch
    for (uint32_t waveIdx = 0; waveIdx < waveNum_; waveIdx++) {
        // 所有 core 必须先同步，确保上一轮的所有 batch 都已完成
        SyncAll();
        
        // 计算当前 wave 中本 block 要处理的 batch 索引
        int64_t currentBatchIdx = static_cast<int64_t>(waveIdx) * parallelBatch_ + batchInWaveIdx;
        
        // 如果当前 batch 索引超出总 batch 数，本轮不处理数据
        // 但仍需参与后续的 SyncAll（由下一轮循环开始处处理）
        bool hasWork = (currentBatchIdx < batchNum_) && (localCoreIdx < frontCoreNum_);
        
        if (hasWork) {
            // 计算当前 batch 的 GM 基地址偏移
            currentBatchBaseOffset_ = currentBatchIdx * outputLastDimValue_;
            
            // 计算当前 block 在当前 batch 内的偏移
            int64_t offsetPerCore = 0;
            uint32_t currentTileNum = numTileData_;
            
            if (localCoreIdx < frontCoreNum_ - 1) {
                offsetPerCore = static_cast<int64_t>(numTileData_) * localCoreIdx;
            } else {
                // localCoreIdx == frontCoreNum_ - 1，处理 tail
                currentTileNum = outputLastDimValue_ - numTileData_ * (frontCoreNum_ - 1);
                offsetPerCore = static_cast<int64_t>(numTileData_) * localCoreIdx;
            }
            
            // 第一阶段：单核局部分块排序
            SortInSingleCore(currentTileNum, offsetPerCore + currentBatchBaseOffset_);
        }
        
        // 再次同步，确保第一阶段的所有 core 都完成了排序
        SyncAll();
        
        // 如果没有工作，跳过本轮后续处理
        if (!hasWork) {
            continue;
        }
        
        // 重置pipe并初始化多核归并阶段缓冲区
        pipe_->Reset();
        uint32_t sortBufferSize = 8;
        pipe_->InitBuffer(sortedQueue_, 1, FP32_MERGE_MAX_LISTS * onceMaxElements_ * sortBufferSize);
        pipe_->InitBuffer(copyInQueue_, 1, FP32_MERGE_MAX_LISTS * onceMaxElements_ * sortBufferSize);
        pipe_->InitBuffer(castValueQueue_, 1, FP32_MERGE_MAX_LISTS * onceMaxElements_ * sizeof(float));
        pipe_->InitBuffer(castIndexQueue_, 1, FP32_MERGE_MAX_LISTS * onceMaxElements_ * sizeof(uint32_t));
        
        if constexpr (std::is_same<int64_t, INDEX_TYPE>::value) {
            pipe_->InitBuffer(outIndexQueue_, 1, FP32_MERGE_MAX_LISTS * onceMaxElements_ * sizeof(INDEX_TYPE));
        }
        
        // 初始化多级归并参数（针对当前 batch）
        listNum_ = frontCoreNum_;
        currentElements_ = numTileData_;
        currentTailElements_ = outputLastDimValue_ - numTileData_ * (frontCoreNum_ - 1);
        workSpaceFlag_ = 0;  // 重置双缓冲标志
        
        // 设置当前 batch 的 workspace（考虑 batchInWaveIdx 偏移）
        uint64_t batchWorkSpaceOffset = batchInWaveIdx * singleBatchWorkspaceSize_ * sizeof(float) * 2; // *2 for double buffer
        workspaceGm_[0].SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(workspaceBaseAddr_ + batchWorkSpaceOffset), 
            singleBatchWorkspaceSize_);
        workspaceGm_[1].SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(workspaceBaseAddr_ + batchWorkSpaceOffset + singleBatchWorkspaceSize_ * sizeof(float)), 
            singleBatchWorkspaceSize_);
        
        // 多级归并循环，直到只剩一个列表
        // 每轮归并：N个列表 -> ceil(N/4)个列表
        uint32_t currentCoreNum;
        uint32_t remainListNum;
        while (listNum_ > FP32_MERGE_MAX_LISTS) {
            workspaceInput_ = workspaceGm_[workSpaceFlag_];
            workspaceOutput_ = workspaceGm_[1 - workSpaceFlag_];
            SortInMultiCore();
            currentCoreNum = (listNum_ + FP32_MERGE_MAX_LISTS - 1) / FP32_MERGE_MAX_LISTS;
            remainListNum = listNum_ - (currentCoreNum - 1) * FP32_MERGE_MAX_LISTS;
            // 新的尾列表大小 = 最后一组所有输入列表的总和
            // (remainListNum - 1) 个满列表 + 原来的尾列表
            currentTailElements_ = currentElements_ * (remainListNum - 1) + currentTailElements_;
            listNum_ = currentCoreNum;
            currentElements_ = currentElements_ * FP32_MERGE_MAX_LISTS;
            workSpaceFlag_ = (workSpaceFlag_ + 1) % 2;
        }
        
        // 最终归并和输出
        workspaceInput_ = workspaceGm_[workSpaceFlag_];
        workspaceOutput_ = workspaceGm_[1 - workSpaceFlag_];
        
        // 更新输出地址到当前 batch 的位置
        outValueGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(outValueBaseAddr_ + currentBatchBaseOffset_ * sizeof(float)));
        outIndexGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ INDEX_TYPE*>(outIndexBaseAddr_ + currentBatchBaseOffset_ * sizeof(INDEX_TYPE)));
        
        FinalSortAndCopy();
    }  // end for waveIdx
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::SortInSingleCore(
    uint32_t tileNum, int64_t offsetPerCore)
{
    CopyInData(tileNum, offsetPerCore);
    LocalTensor<float> inputLocal = inputQueue_.DeQue<float>();
    LocalTensor<float> sortedValueLocal = sortedValueUb_.Get<float>();
    LocalTensor<uint32_t> sortedValueIndexLocal = sortedValueIndexUb_.Get<uint32_t>();
    
    InitIndexLocal(tileNum, sortedValueIndexLocal, offsetPerCore);
    DoLocalSort(tileNum, inputLocal, sortedValueLocal, sortedValueIndexLocal);
    CopyOutWorkSpace(tileNum, offsetPerCore, sortedValueLocal);
    
    inputQueue_.FreeTensor(inputLocal);
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::CopyInData(
    uint32_t tileNum, int64_t offsetPerCore)
{
    LocalTensor<float> inputLocal = inputQueue_.AllocTensor<float>();
    // 升序填充NaN（确保排到最后），降序填充-INF（确保排到最后）
    float defaultValue = IS_DESCEND ? -INFINITY : NAN;
    uint32_t alignTile = AlignToBlock(tileNum);
    
    Duplicate(inputLocal, defaultValue, alignTile);
    
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventId);
    WaitFlag<HardEvent::V_MTE2>(eventId);
    
    uint32_t currTileSizeAlign = AlignToBlock(tileNum);
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = tileNum * sizeof(float);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    
    DataCopyPadExtParams<float> padParams;
    padParams.isPad = true;
    padParams.rightPadding = currTileSizeAlign - tileNum;
    padParams.paddingValue = defaultValue;
    
    AscendC::DataCopyPad(inputLocal, inputValueGm_[offsetPerCore], copyParams, padParams);
    inputQueue_.EnQue(inputLocal);
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::InitIndexLocal(
    uint32_t tileNum, LocalTensor<uint32_t> sortedValueIndexLocal, int64_t offsetPerCore)
{
    PipeBarrier<PIPE_ALL>();
    LocalTensor<int32_t> tempIndexLocal = sortedValueIndexLocal.ReinterpretCast<int32_t>();
    ArithProgression<int32_t>(tempIndexLocal, static_cast<int32_t>(offsetPerCore), 1, tileNum);
    PipeBarrier<PIPE_ALL>();
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::DoLocalSort(
    uint32_t tileNum, LocalTensor<float> inputLocal, 
    LocalTensor<float> sortedValueLocal, LocalTensor<uint32_t> sortedValueIndexLocal)
{
    AscendC::LocalTensor<float> sortTempLocal = sortTempBuf_.Get<float>();
    AscendC::LocalTensor<float> concatTempLocal = concatTempBuf_.Get<float>();
    
    uint32_t aglinTileNum = AlignToBlock(tileNum);
    uint32_t sortRepeatTimes = (aglinTileNum + FP32_DEAL_NUM_ONCE - 1) / FP32_DEAL_NUM_ONCE;
    uint32_t concatRepeatTimes = (aglinTileNum + 16 - 1) / 16;
    
    // 降序时翻转符号位，使降序变为升序处理
    // vbs sort只支持升序，降序需要转换
    if constexpr (!IS_DESCEND) {
        FlipSignBit(inputLocal, aglinTileNum);
    }
    
    // 执行vbs sort
    // Concat: 将输入数据打包为sort所需的格式
    AscendC::LocalTensor<float> concatLocal;
    AscendC::Concat(concatLocal, inputLocal, concatTempLocal, concatRepeatTimes);
    AscendC::Sort<float, true>(sortedValueLocal, concatLocal, sortedValueIndexLocal, sortTempLocal, sortRepeatTimes);
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::FlipSignBit(
    LocalTensor<float> xLocal, uint32_t aglinTileNum)
{
    AscendC::LocalTensor<int32_t> castTensor = xLocal.template ReinterpretCast<int32_t>();
    AscendC::Adds(castTensor, castTensor, FP32_SIGN_BIT_FLIP, aglinTileNum);
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::CopyOutWorkSpace(
    uint32_t tileNum, int64_t offsetPerCore, LocalTensor<float> sortedValueLocal)
{
    event_t eventIdVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
    
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = GetSortLen(tileNum) * sizeof(float);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    
    DataCopyPad(workspaceGm_[0][GetSortOffset(static_cast<uint32_t>(offsetPerCore))], 
                sortedValueLocal, copyParams);
}

// 第二阶段：多核归并
template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::SortInMultiCore()
{
    uint32_t needCoreNum = (listNum_ + FP32_MERGE_MAX_LISTS - 1) / FP32_MERGE_MAX_LISTS;
    if (blockIdx_ < needCoreNum) {
        MultiCoreInit();
        for (; allRemainElements_ > 0;) {
            CopyInMultiCore();
            UpdateMrgParam();
            DealingMergeSort();
            UpdateSortInfo();
            CopyOutMultiCore();
        }
        ClearCache();
    }
    // 所有 block 都需要 SyncAll，但只有 blockIdx_ < needCoreNum 的才执行计算
    SyncAll();
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::MultiCoreInit()
{
    // 计算当前 block 在输入列表中的起始位置
    uint32_t blockStartList = blockIdx_ * FP32_MERGE_MAX_LISTS;
    
    // 调试信息
    printf("[DEBUG MultiCoreInit] blockIdx=%u, listNum_=%ld, currentElements_=%ld, currentTailElements_=%ld\n", 
           blockIdx_, listNum_, currentElements_, currentTailElements_);
    
    // 计算当前 block 负责的输出起始偏移
    // 前面的 block 每个输出 currentElements_ * FP32_MERGE_MAX_LISTS 个元素
    // 最后一个 block 可能输出更少
    uint32_t outputOffsetElements = 0;
    uint32_t fullBlocks = (listNum_ - 1) / FP32_MERGE_MAX_LISTS;  // 前面有多少个满4路的block
    
    if (blockIdx_ < fullBlocks) {
        // 当前 block 是满4路的，输出大小 = 4 * currentElements_
        outputOffsetElements = blockIdx_ * FP32_MERGE_MAX_LISTS * currentElements_;
    } else if (blockIdx_ == fullBlocks) {
        // 当前 block 是最后一个，需要计算前面所有 block 的总输出
        outputOffsetElements = fullBlocks * FP32_MERGE_MAX_LISTS * currentElements_;
    } else {
        // 当前 block 不需要处理（超出需要的 core 数）
        outputOffsetElements = 0;
    }
    
    outOffset_ = GetSortOffset(outputOffsetElements);
    
    // 清零 listSortedNums_
    for (int64_t i = 0; i < FP32_MERGE_MAX_LISTS; i++) {
        listSortedNums_[i] = 0;
    }
    
    for (int64_t i = 0; i < FP32_MERGE_MAX_LISTS; i++) {
        uint32_t blockNum = blockStartList + i;
        if (blockNum < listNum_ - 1) {
            listRemainElements_[i] = currentElements_;
            offsets_[i] = GetSortOffset(blockNum * static_cast<uint32_t>(currentElements_));
            allRemainElements_ += listRemainElements_[i];
            printf("[DEBUG MultiCoreInit] i=%ld, blockNum=%u, offsets_[i]=%ld, listRemainElements_[i]=%ld\n", 
                   i, blockNum, offsets_[i], listRemainElements_[i]);
        } else if (blockNum == listNum_ - 1) {
            listRemainElements_[i] = currentTailElements_;
            offsets_[i] = GetSortOffset(blockNum * static_cast<uint32_t>(currentElements_));
            allRemainElements_ += currentTailElements_;
            printf("[DEBUG MultiCoreInit] i=%ld, blockNum=%u (tail), offsets_[i]=%ld, listRemainElements_[i]=%ld\n", 
                   i, blockNum, offsets_[i], listRemainElements_[i]);
        } else {
            listRemainElements_[i] = 0;
            printf("[DEBUG MultiCoreInit] i=%ld, blockNum=%u (unused)\n", i, blockNum);
        }
    }
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::CopyInMultiCore()
{
    LocalTensor<float> ubMainInput = copyInQueue_.AllocTensor<float>();
    remainListNum_ = 0;
    
    // 调试信息
    printf("[DEBUG CopyInMultiCore] blockIdx=%u\n", blockIdx_);
    
    for (int64_t i = 0, j = 0; i < FP32_MERGE_MAX_LISTS; i++) {
        dealLengths_[i] = (onceMaxElements_ > listRemainElements_[i]) ? listRemainElements_[i] : onceMaxElements_;
        if (dealLengths_[i] > 0) {
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = GetSortLen(static_cast<uint32_t>(dealLengths_[i])) * sizeof(float);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            
            DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
            uint32_t ubOffset = GetSortLen(static_cast<uint32_t>(onceMaxElements_)) * i;
            printf("[DEBUG CopyInMultiCore] i=%ld, dealLengths_[i]=%ld, listRemainElements_[i]=%ld, offsets_[i]=%ld, ubOffset=%u\n", 
                   i, dealLengths_[i], listRemainElements_[i], offsets_[i], ubOffset);
            DataCopyPad(ubMainInput[ubOffset], 
                       workspaceInput_[offsets_[i]], copyParams, padParams);
            
            elementCountList_[j] = static_cast<uint16_t>(dealLengths_[i]);
            remainListNum_ += 1;
            j++;
        }
    }
    copyInQueue_.EnQue(ubMainInput);
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::UpdateMrgParam()
{
    if (remainListNum_ == 2) {
        elementCountList_[2] = 0;
        elementCountList_[3] = 0;
        validBitTail_ = 0b0011;
    } else if (remainListNum_ == 3) {
        elementCountList_[3] = 0;
        validBitTail_ = 0b0111;
    } else if (remainListNum_ == 4) {
        validBitTail_ = 0b1111;
    } else {
        elementCountList_[1] = 0;
        elementCountList_[2] = 0;
        elementCountList_[3] = 0;
        validBitTail_ = 0b0001;
    }
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::DealingMergeSort()
{
    LocalTensor<float> sortTempBuffer = sortedQueue_.AllocTensor<float>();
    LocalTensor<float> ubMainInput = copyInQueue_.DeQue<float>();
    
    // 调试信息
    printf("[DEBUG DealingMergeSort] blockIdx=%u, remainListNum_=%ld\n", blockIdx_, remainListNum_);
    for (int64_t i = 0; i < FP32_MERGE_MAX_LISTS; i++) {
        printf("[DEBUG DealingMergeSort] dealLengths_[%ld]=%ld\n", i, dealLengths_[i]);
    }
    
    LocalTensor<float> tmpUbInputs[4];
    for (int64_t i = 0, j = 0; i < FP32_MERGE_MAX_LISTS; i++) {
        if (dealLengths_[i] > 0) {
            uint32_t ubOffset = GetSortLen(static_cast<uint32_t>(onceMaxElements_)) * i;
            printf("[DEBUG DealingMergeSort] tmpUbInputs[%ld] offset=%u\n", j, ubOffset);
            tmpUbInputs[j] = ubMainInput[ubOffset];
            j++;
        }
    }
    
    // 执行多路归并
    if (remainListNum_ == 2) {
        MrgSortSrcList sortListTail = MrgSortSrcList(tmpUbInputs[0], tmpUbInputs[1], tmpUbInputs[0], tmpUbInputs[0]);
        MrgSort<float, true>(sortTempBuffer, sortListTail, elementCountList_, listSortedNums_, validBitTail_, 1);
    } else if (remainListNum_ == 3) {
        MrgSortSrcList sortListTail = MrgSortSrcList(tmpUbInputs[0], tmpUbInputs[1], tmpUbInputs[2], tmpUbInputs[0]);
        MrgSort<float, true>(sortTempBuffer, sortListTail, elementCountList_, listSortedNums_, validBitTail_, 1);
    } else if (remainListNum_ == 4) {
        MrgSortSrcList sortListTail = MrgSortSrcList(tmpUbInputs[0], tmpUbInputs[1], tmpUbInputs[2], tmpUbInputs[3]);
        MrgSort<float, true>(sortTempBuffer, sortListTail, elementCountList_, listSortedNums_, validBitTail_, 1);
    } else {
        AscendC::Copy(sortTempBuffer, tmpUbInputs[0], 
                     AlignToBlock(static_cast<uint32_t>(elementCountList_[0])));
        listSortedNums_[0] = elementCountList_[0];
    }
    
    sortedQueue_.EnQue(sortTempBuffer);
    copyInQueue_.FreeTensor(ubMainInput);
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::UpdateSortInfo()
{
    curLoopSortedNum_ = 0;
    for (int64_t i = 0, j = 0; i < FP32_MERGE_MAX_LISTS; i++) {
        if (dealLengths_[i] > 0) {
            listRemainElements_[i] -= listSortedNums_[j];
            allRemainElements_ -= listSortedNums_[j];
            offsets_[i] += GetSortOffset(listSortedNums_[j]);
            curLoopSortedNum_ += listSortedNums_[j];
            j++;
        }
    }
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::CopyOutMultiCore()
{
    LocalTensor<float> sortTempBuffer = sortedQueue_.DeQue<float>();
    
    uint32_t len = static_cast<uint32_t>(curLoopSortedNum_);
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = GetSortLen(len) * sizeof(float);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    
    DataCopyPad(workspaceOutput_[outOffset_], sortTempBuffer, copyParams);
    outOffset_ += GetSortOffset(len);
    
    sortedQueue_.FreeTensor<float>(sortTempBuffer);
}

// 第三阶段：最终归并和输出
template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::FinalSortAndCopy()
{
    // 每个 batch 的 0 号 core 执行最终归并
    // localCoreIdx = blockIdx_ % corePerBatch_
    uint32_t localCoreIdx = blockIdx_ % corePerBatch_;
    if (localCoreIdx == 0) {
        FinalSortInit();
        for (; allRemainElements_ > 0;) {
            CopyInMultiCore();
            UpdateMrgParam();
            DealingMergeSort();
            UpdateSortInfo();
            ExtractAndCopyOut();
        }
        ClearCache();
    }
    SyncAll();
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::FinalSortInit()
{
    outOffset_ = 0;
    allRemainElements_ = 0;
    
    // 清零 listSortedNums_
    for (int64_t i = 0; i < FP32_MERGE_MAX_LISTS; i++) {
        listSortedNums_[i] = 0;
    }
    
    for (int64_t i = 0; i < FP32_MERGE_MAX_LISTS; i++) {
        if (i < listNum_ - 1) {
            listRemainElements_[i] = currentElements_;
            offsets_[i] = GetSortOffset(i * static_cast<uint32_t>(currentElements_));
            allRemainElements_ += listRemainElements_[i];
        } else if (i == listNum_ - 1) {
            listRemainElements_[i] = currentTailElements_;
            offsets_[i] = GetSortOffset(i * static_cast<uint32_t>(currentElements_));
            allRemainElements_ += currentTailElements_;
        } else {
            listRemainElements_[i] = 0;
        }
    }
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::ExtractAndCopyOut()
{
    LocalTensor<INDEX_TYPE> ubOutput2;
    if constexpr (std::is_same<int64_t, INDEX_TYPE>::value) {
        ubOutput2 = outIndexQueue_.AllocTensor<INDEX_TYPE>();
    }
    
    LocalTensor<float> sortTempBuffer = sortedQueue_.DeQue<float>();
    LocalTensor<float> castValue = castValueQueue_.AllocTensor<float>();
    LocalTensor<uint32_t> castIndex = castIndexQueue_.AllocTensor<uint32_t>();
    
    // 提取排序后的值和索引
    uint32_t extractRepeatTimes = (static_cast<uint32_t>(curLoopSortedNum_) + FP32_DEAL_NUM_ONCE - 1) / FP32_DEAL_NUM_ONCE;
    AscendC::Extract(castValue, castIndex, sortTempBuffer, extractRepeatTimes);
    
    // 如果是升序，恢复符号位（因为之前翻转过）
    if constexpr (!IS_DESCEND) {
        FlipSignBit(castValue, AlignToBlock(static_cast<uint32_t>(curLoopSortedNum_)));
    }
    
    // 写回值
    DataCopyExtParams copyParamsValue;
    copyParamsValue.blockCount = 1;
    copyParamsValue.blockLen = static_cast<uint32_t>(curLoopSortedNum_) * sizeof(float);
    copyParamsValue.srcStride = 0;
    copyParamsValue.dstStride = 0;
    
    DataCopyExtParams copyParamsIndex;
    copyParamsIndex.blockCount = 1;
    copyParamsIndex.blockLen = static_cast<uint32_t>(curLoopSortedNum_) * sizeof(INDEX_TYPE);
    copyParamsIndex.srcStride = 0;
    copyParamsIndex.dstStride = 0;
    
    castValueQueue_.EnQue(castValue);
    castValue = castValueQueue_.DeQue<float>();
    DataCopyPad(outValueGm_[outOffset_], castValue, copyParamsValue);
    castValueQueue_.FreeTensor(castValue);
    
    // 处理索引
    uint32_t sortedIndexAlign = AlignToBlock(static_cast<uint32_t>(curLoopSortedNum_));
    LocalTensor<int32_t> castIndexTemp = castIndex.template ReinterpretCast<int32_t>();
    
    if constexpr (std::is_same<int64_t, INDEX_TYPE>::value) {
        AscendC::Cast(ubOutput2, castIndexTemp, AscendC::RoundMode::CAST_NONE, sortedIndexAlign);
        outIndexQueue_.EnQue(ubOutput2);
        ubOutput2 = outIndexQueue_.DeQue<INDEX_TYPE>();
        DataCopyPad(outIndexGm_[outOffset_], ubOutput2, copyParamsIndex);
        outIndexQueue_.FreeTensor(ubOutput2);
    } else {
        castIndexQueue_.EnQue(castIndex);
        castIndex = castIndexQueue_.DeQue<uint32_t>();
        // 直接使用 uint32_t 类型的 castIndex，避免与 GlobalTensor<INDEX_TYPE> 类型冲突
        DataCopyPad(outIndexGm_[outOffset_], castIndex, copyParamsIndex);
        castIndexQueue_.FreeTensor(castIndex);
    }
    
    sortedQueue_.FreeTensor(sortTempBuffer);
    outOffset_ += curLoopSortedNum_;
}

template <bool IS_DESCEND, typename INDEX_TYPE>
__aicore__ inline void MergeSortFp32MultiLevel<IS_DESCEND, INDEX_TYPE>::ClearCache()
{
    allRemainElements_ = 0;
    outOffset_ = 0;
    remainListNum_ = 0;
    for (int64_t i = 0; i < FP32_MERGE_MAX_LISTS; i++) {
        offsets_[i] = 0;
        listRemainElements_[i] = 0;
        elementCountList_[i] = 0;
    }
}

#endif // MERGE_SORT_FP32_MULTI_LEVEL_H
