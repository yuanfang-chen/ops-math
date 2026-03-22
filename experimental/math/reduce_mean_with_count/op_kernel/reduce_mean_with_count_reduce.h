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
 * \file reduce_mean_with_count_reduce.h
 * \brief Reduction operations for reduce_mean_with_count
 */

#ifndef __REDUCE_MEAN_WITH_COUNT_REDUCE_H__
#define __REDUCE_MEAN_WITH_COUNT_REDUCE_H__

#include "reduce_mean_with_count.h"

namespace NsReduceMeanWithCount {


// 归约单个核心中的UB块，结果存放在reducedTempTensor中
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ReduceInsideCore(const Method1Block &block)
{
    // 计算mean_with_count
    CalcMeanWithCount(block);

    // 小块归约
    SmallReduce(block);

    // 大块归约
    BigReduceA(block);
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::CalcMeanWithCount(const Method1Block &block)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX_.DeQue<T>();
    AscendC::LocalTensor<T> countLocal = inputQueueCount_.DeQue<T>();
    AscendC::LocalTensor<T> countSumLocal = inputQueueCountSum_.DeQue<T>();

    AscendC::LocalTensor<DTYPE> tempTensor1 = calcTmp1.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> tempTensor2 = calcTmp2.Get<DTYPE>();

    // 对齐问题
    const size_t coreUBLen = block.sn_R * block.sn_A * tilingData->arsFAxis.sF_AlignedToVectorW;

    // 计算结果 x*count/sum
    if constexpr (!std::is_same<T,DTYPE>::value) {
        AscendC::LocalTensor<DTYPE> castTmp1Local = castTmp1.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> castTmp2Local = castTmp2.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> castTmp3Local = castTmp3.Get<DTYPE>();

        AscendC::Cast<DTYPE, T>(castTmp1Local, xLocal, RoundMode::CAST_ODD, coreUBLen);
        AscendC::Cast<DTYPE, T>(castTmp2Local, countLocal, RoundMode::CAST_ODD, coreUBLen);
        AscendC::Cast<DTYPE, T>(castTmp3Local, countSumLocal, RoundMode::CAST_ODD, coreUBLen);

        AscendC::Mul(tempTensor1, castTmp1Local, castTmp2Local, coreUBLen);
        AscendC::Div(tempTensor2, tempTensor1, castTmp3Local, coreUBLen);
    } else {
        AscendC::Mul(tempTensor1, xLocal, countLocal, coreUBLen);
        AscendC::Div(tempTensor2, tempTensor1, countSumLocal, coreUBLen);
    }

    inputQueueX_.FreeTensor(xLocal);
    inputQueueX_.FreeTensor(countLocal);
    inputQueueX_.FreeTensor(countSumLocal);
}

// 归约掉小块中的R维度
// 将smallBlock中的数据按R维度归约，结果存入reducedTempTensor
// 当sF <= VECTOR_OP_MASK_LENGTH时，使用单次WholeReduceSum
// 否则使用两次WholeReduceSum处理256字节数据块
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::SmallReduce(const Method1Block &block)
{
    AscendC::LocalTensor<DTYPE> smallBlock = calcTmp2.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmpReduce.Get<DTYPE>();
    
    const int32_t fa = tilingData->arsFAxis.fa;
    const int32_t faAligned = tilingData->arsFAxis.sFA_AlignedToVectorW;
    const int32_t sfAligned = tilingData->arsFAxis.sF_AlignedToVectorW;
    
    if (sfAligned <= VECTOR_OP_MASK_LENGTH) {
        ProcessSingleReduce(smallBlock, reducedTempTensor, fa, faAligned, sfAligned);
    } else {
        ProcessDoubleReduce(smallBlock, reducedTempTensor, fa, faAligned, sfAligned);
    }
}

// 单次WholeReduceSum处理路径
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ProcessSingleReduce(
    AscendC::LocalTensor<DTYPE>& smallBlock,
    AscendC::LocalTensor<DTYPE>& reducedTempTensor,
    int32_t fa, int32_t faAligned, int32_t sfAligned, const Method1Block &block)
{
    size_t reducedTempTensorOffset = 0;
    size_t smallBlockOffset = 0;
    
    // 遍历R维度和A维度的sf小块
    for (int32_t r = 0; r < block.sn_R; r++) {
        for (int32_t a = 0; a < block.sn_A; a++) {
            // 对每个inner_a进行归约
            for (int32_t innerA = 0; innerA < fa; ++innerA) {
                AscendC::WholeReduceSum<DTYPE>(
                    reducedTempTensor[reducedTempTensorOffset + innerA],  // dst
                    smallBlock[smallBlockOffset],                         // src
                    tilingData->arsFAxis.mask[innerA][0],                // mask
                    1,                                             // repeatTime
                    1,                                           // dstRepStride
                    1,                                           // srcBlkStride
                    1                                            // srcRepStride
                );
            }
            
            // 更新偏移量
            reducedTempTensorOffset += faAligned;
            smallBlockOffset += sfAligned;
        }
    }
}

// 双次WholeReduceSum处理路径（处理256字节数据块）
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ProcessDoubleReduce(
    AscendC::LocalTensor<DTYPE>& smallBlock,
    AscendC::LocalTensor<DTYPE>& reducedTempTensor,
    int32_t fa, int32_t faAligned, int32_t sfAligned, const Method1Block &block)
{
    // 获取临时缓冲区，用于存储两次归约的中间结果
    AscendC::LocalTensor<DTYPE> countTempTensor = calcTmp1.Get<DTYPE>();
    
    // 计算256字节对应的元素数量
    constexpr int32_t kVectorOpDataBlockLen = VECTOR_OP_DATABLOCK_SIZE / sizeof(DTYPE);
    
    size_t smallBlockOffset = 0;
    size_t reducedTempTensorOffset = 0;
    
    // 遍历R维度和A维度的sf小块
    for (int32_t r = 0; r < block.sn_R; r++) {
        for (int32_t a = 0; a < block.sn_A; a++) {

            // 对每个inner_a进行归约
            for (int32_t innerA = 0; innerA < fa; innerA++) {
                // 第一次归约：处理sf_Aligned前256字节
                AscendC::WholeReduceSum(
                    countTempTensor[innerA],                              // dst
                    smallBlock[smallBlockOffset],                         // src
                    tilingData->arsFAxis.mask[innerA][0],                // mask
                    1,                                             // repeatTime
                    1,                                           // dstRepStride
                    1,                                           // srcBlkStride
                    1                                            // srcRepStride
                );
                
                // 第二次归约：处理sf_Aligned后256字节
                AscendC::WholeReduceSum(
                    countTempTensor[innerA + faAligned],                  // dst
                    smallBlock[smallBlockOffset + kVectorOpDataBlockLen], // src
                    tilingData->arsFAxis.mask[innerA][1],                // mask
                    1,                                             // repeatTime
                    1,                                           // dstRepStride
                    1,                                           // srcBlkStride
                    1                                            // srcRepStride
                );
            }
            
            // 合并两次归约的结果
            AscendC::Add(
                reducedTempTensor[reducedTempTensorOffset],
                countTempTensor,
                countTempTensor[faAligned],
                fa
            );
            
            // 更新偏移量
            reducedTempTensorOffset += faAligned;
            smallBlockOffset += sfAligned;
        }
    }
}

// 归约掉核内小块间的R
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::BigReduceA(const Method1Block &block)
{
    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmpReduce.Get<DTYPE>();
    for(int i=0; i<block.sn_A; i++) {

        // 归约R轴，二叉树求和
        for(int delta_j=1; delta_j<block.sn_R; delta_j*=2) {
            for(int j=0; j<block.sn_R-delta_j; j+=delta_j) {
                AscendC::LocalTensor<DTYPE> A = reducedTempTensor[
                    (i*block.sn_R+j) * tilingData->arsFAxis.sFA_AlignedToVectorW
                ];
                AscendC::LocalTensor<DTYPE> B = reducedTempTensor[
                    (i*block.sn_R+j+delta_j) * tilingData->arsFAxis.sFA_AlignedToVectorW
                ];
                // A+=B
                AscendC::Add(A, A, B, tilingData->arsFAxis.sFA);
            }
        }
    }
}

// 结果存放在reducedTempTensor中，长度为n_a * tilingData->innerACntAligned
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ReduceBetweenCore(const Method1Block &block)
{
    size_t N_A = tilingData->arsFAxis.A_QAxis.totalQ;
    size_t blockIdx = block.blockIdx;
    size_t smallBlockSize = N_A * tilingData->arsFAxis.sFA_AlignedToVectorW;
    size_t reduceSyncGMBegin = smallBlockSize*(blockIdx/2);

    // 长度为 n_a*I_a*ceil(K/2)
    AscendC::GlobalTensor<DTYPE> reduceInGlobalMemory = workGlobalMemory[reduceSyncGMBegin];
    AscendC::LocalTensor<DTYPE> reduceLocalMemory = calcTmpReduce.Get<DTYPE>();

    // 搬出
    if((blockIdx&1) == 0){
        AscendC::DataCopy(reduceInGlobalMemory, reduceLocalMemory, smallBlockSize);
    }

    size_t availableCores = getAvailableRCores(block, tilingData->method1BlockAxis);
    bool finished = blockIdx >= availableCores;

    if(!finished) {
        for(size_t i=1; i*2<availableCores; i<<=1) {
            
            // 搬入
            if(i>1 && !finished) {
                if(blockIdx & i) {
                    AscendC::DataCopy(
                        reduceLocalMemory,
                        reduceInGlobalMemory,
                        smallBlockSize
                    );
                }
            }

            // 搬出
            if(!finished) {
                if((blockIdx & i)==1) {
                    AscendC::SetAtomicAdd<DTYPE>();
                    AscendC::DataCopy(
                        workGlobalMemory[smallBlockSize*((blockIdx-i)/2)],
                        reduceLocalMemory,
                        smallBlockSize);
                    AscendC::SetAtomicNone();

                    finished = true;

                } else if(blockIdx+i < availableCores){
                    // 等待另一核心
                    auto sync_buf = syncLocalMemory.AllocTensor<int32_t>();
                    AscendC::IBWait(syncGlobalMemory, sync_buf, blockIdx+i, 0);
                    syncLocalMemory.FreeTensor(sync_buf);
                }

                if(blockIdx>0) {
                    // 本核心任务完成
                    auto sync_buf = syncLocalMemory.AllocTensor<int32_t>();
                    AscendC::IBSet(syncGlobalMemory, sync_buf, blockIdx, 0);
                    syncLocalMemory.FreeTensor(sync_buf);
                }
            }
            
        }
    }

    // 搬入
    if(blockIdx==0) {
        AscendC::DataCopy(
            reduceLocalMemory,
            reduceInGlobalMemory,
            smallBlockSize
        );
        {
            auto sync_buf = syncLocalMemory.AllocTensor<int32_t>();
            AscendC::IBSet(syncGlobalMemory, sync_buf, blockIdx, 1);
            syncLocalMemory.FreeTensor(sync_buf);
        }
    } else {
        // 屏障
        {
            auto sync_buf = syncLocalMemory.AllocTensor<int32_t>();
            AscendC::IBWait(syncGlobalMemory, sync_buf, blockIdx-1, 1);
            syncLocalMemory.FreeTensor(sync_buf);
        }
        if(blockIdx+1<availableCores) {
            auto sync_buf = syncLocalMemory.AllocTensor<int32_t>();
            AscendC::IBSet(syncGlobalMemory, sync_buf, blockIdx, 1);
            syncLocalMemory.FreeTensor(sync_buf);
        }
    }
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_REDUCE_H__
