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
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ReduceInsideCore()
{
    AscendC::LocalTensor<T> xLocal = inputQueueX_.DeQue<T>();
    AscendC::LocalTensor<T> countLocal = inputQueueCount_.DeQue<T>();
    AscendC::LocalTensor<T> countSumLocal = inputQueueCountSum_.DeQue<T>();

    AscendC::LocalTensor<DTYPE> tempTensor1 = calcTmp1.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> tempTensor2 = calcTmp2.Get<DTYPE>();

    const size_t coreUBLen = this->sn_A * this->sn_R * tilingData->sF_Aligned;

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

    // 小块归约
    SmallReduce();

    // 大块归约
    BigReduceA();


    inputQueueX_.FreeTensor(xLocal);
    inputQueueX_.FreeTensor(countLocal);
    inputQueueX_.FreeTensor(countSumLocal);
}

// 归约掉小块中的R维度
// 将smallBlock中的数据按R维度归约，结果存入reducedTempTensor
// 当sF <= VECTOR_OP_MASK_LENGTH时，使用单次WholeReduceSum
// 否则使用两次WholeReduceSum处理256字节数据块
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::SmallReduce()
{
    AscendC::LocalTensor<DTYPE> smallBlock = calcTmp2.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmpReduce.Get<DTYPE>();
    
    const int32_t fa = tilingData->sFA;
    const int32_t faAligned = tilingData->sFA_Aligned;
    const int32_t sfAligned = tilingData->sF_Aligned;
    
    
    if (tilingData->sF <= VECTOR_OP_MASK_LENGTH) {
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
    int32_t fa, int32_t faAligned, int32_t sfAligned)
{
    size_t smallBlockOffset = 0;
    size_t reducedTempTensorOffset = 0;
    
    // 遍历A维度和R维度
    for (int32_t QA = 0; QA < sn_A; QA++) {
        for (int32_t QR = 0; QR < sn_R; QR++) {
            // 对每个inner_a进行归约
            for (int32_t innerA = 0; innerA < fa; ++innerA) {
                AscendC::WholeReduceSum<DTYPE>(
                    reducedTempTensor[reducedTempTensorOffset + innerA],  // dst
                    smallBlock[smallBlockOffset],                          // src
                    tilingData->mask[innerA][0],                           // mask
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
    int32_t fa, int32_t faAligned, int32_t sfAligned)
{
    // 获取临时缓冲区，用于存储两次归约的中间结果
    AscendC::LocalTensor<DTYPE> countTempTensor = calcTmp1.Get<DTYPE>();
    
    // 计算256字节对应的元素数量
    constexpr int32_t kVectorOpDataBlockLen = VECTOR_OP_DATABLOCK_SIZE / sizeof(DTYPE);
    
    size_t smallBlockOffset = 0;
    size_t reducedTempTensorOffset = 0;
    
    for (int32_t QA = 0; QA < sn_A; ++QA) {
        for (int32_t QR = 0; QR < sn_R; ++QR) {

            // 对每个inner_a进行两次归约（处理256字节数据块）
            for (int32_t innerA = 0; innerA < fa; innerA++) {
                // 第一次归约：处理前256字节
                AscendC::WholeReduceSum(
                    countTempTensor[innerA],                              // dst
                    smallBlock[smallBlockOffset],                          // src
                    tilingData->mask[innerA][0],                           // mask
                    1,                                             // repeatTime
                    1,                                           // dstRepStride
                    1,                                           // srcBlkStride
                    1                                            // srcRepStride
                );
                
                // 第二次归约：处理后256字节
                AscendC::WholeReduceSum(
                    countTempTensor[innerA + faAligned],                   // dst
                    smallBlock[smallBlockOffset + kVectorOpDataBlockLen],  // src
                    tilingData->mask[innerA][1],                           // mask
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
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::BigReduceA()
{
    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmpReduce.Get<DTYPE>();
    for(int i=0; i<sn_A; i++) {

        // 归约R轴，二叉树求和
        for(int d=1; d<sn_R; d*=2) {
            for(int j=0; j<sn_R-d; j+=d) {
                AscendC::LocalTensor<DTYPE> A = reducedTempTensor[
                    (i*sn_R+j) * tilingData->sFA_Aligned
                ];
                AscendC::LocalTensor<DTYPE> B = reducedTempTensor[
                    (i*sn_R+j+d) * tilingData->sFA_Aligned
                ];
                // A+=B
                AscendC::Add(A, A, B, tilingData->sFA);
            }
        }
    }
}

// 结果存放在reducedTempTensor中，长度为n_a * tilingData->innerACntAligned
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ReduceBetweenCore(int roundR)
{
    size_t blockIdx = GetBlockIdx();
    size_t smallBlockSize = tilingData->n_A * tilingData->sFA_Aligned;
    size_t globalMemoryBegin = smallBlockSize*(blockIdx/2);
    const int64_t roundQ_R_Len = roundR < tilingData->bigRoundR ? tilingData->n_R : tilingData->n_R_small;

    // 长度为 n_a*I_a*ceil(K/2)
    AscendC::GlobalTensor<DTYPE> reduceInGlobalMemory = workGlobalMemory[globalMemoryBegin];
    AscendC::LocalTensor<DTYPE> reduceLocalMemory = calcTmpReduce.Get<DTYPE>();

    if((blockIdx&1) == 0){
        AscendC::DataCopy(reduceInGlobalMemory, reduceLocalMemory, smallBlockSize);
    }


    size_t availableCores = AscendC::Std::min(GetBlockNum(), roundQ_R_Len);
    bool finished = blockIdx>=availableCores;

    if(!finished)
    for(size_t i=1; i*2<GetBlockNum(); i<<=1) {
        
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
    AscendC::SyncAll();
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_REDUCE_H__
