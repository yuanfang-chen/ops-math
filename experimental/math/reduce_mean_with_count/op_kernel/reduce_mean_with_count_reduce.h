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

// 结果存放在reducedTempTensor中
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ReduceInsideCore()
{
    AscendC::LocalTensor<T> xLocal = inputQueueX_.DeQue();
    AscendC::LocalTensor<T> countLocal = inputQueueCount_.DeQue();
    AscendC::LocalTensor<T> countSumLocal = inputQueueCountSum_.DeQue();

    AscendC::LocalTensor<DTYPE> tempTensor1 = calcTmp1.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> tempTensor2 = calcTmp2.Get<DTYPE>();

    // 计算结果
    if constexpr (!std::is_same<T,DTYPE>::value) {
        AscendC::LocalTensor<DTYPE> castTmp1Local = castTmp1.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> castTmp2Local = castTmp2.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> castTmp3Local = castTmp3.Get<DTYPE>();

        AscendC::Cast<DTYPE, T>(castTmp1Local, xLocal);
        AscendC::Cast<DTYPE, T>(castTmp2Local, countLocal);
        AscendC::Cast<DTYPE, T>(castTmp3Local, countSumLocal);

        AscendC::Mul(tempTensor1, castTmp1Local, castTmp2Local, this->currentSmallBlockInputLen);
        AscendC::Div(tempTensor2, tempTensor1, castTmp3Local, this->currentSmallBlockInputLen);
    } else {
        AscendC::Mul(tempTensor1, xLocal, countLocal, this->currentSmallBlockInputLen);
        AscendC::Div(tempTensor2, tempTensor1, countSumLocal, this->currentSmallBlockInputLen);
    }

    // 小块归约
    SmallReduce();

    // 大块归约
    BigReduceA();


    inputQueueX_.FreeTensor(xLocal);
    inputQueueX_.FreeTensor(countLocal);
    inputQueueX_.FreeTensor(countSumLocal);
}

// 归约掉小块中的R
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::SmallReduce()
{
    AscendC::LocalTensor<DTYPE> smallBlock = calcTmp2.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmpReduce.Get<DTYPE>();
    
    if(tilingData->smallBlockInputLen <= VECTOR_OP_MASK_LENGTH) {
        // 1次WholeReduceSum
        size_t smallBlockBegin=0, reducedTempTensorBegin=0;
        for(int outer_a=0; outer_a<currentCoreTileALen; outer_a++) {
            for(int outer_r=0; outer_r<currentCoreTileRLen; outer_r++) {

                for(int inner_a=0; inner_a<tilingData->innerACnt; inner_a++) {
                    AscendC::WholeReduceSum(
                        reducedTempTensor[
                            reducedTempTensorBegin +
                            inner_a
                        ], //dst
                        smallBlock[smallBlockBegin], //src
                        tilingData->mask[inner_a][0], //mask
                        1, //repeatTime
                        1, //dstRepStride
                        1, //srcBlkStride，mask已经确定了
                        1 //srcRepStride
                    );
                }

                reducedTempTensorBegin += tilingData->innerACntAligned;
                smallBlockBegin += tilingData->smallBlockInputLenAligned;
            }
        }
    } else {
        // TODO 检查calcTmp1空间够不够用（2*tilingData->innerACntAligned）
        AscendC::LocalTensor<DTYPE> countTempTensor = calcTmp1.Get<DTYPE>();
        // 2次WholeReduceSum
        size_t smallBlockBegin=0, reducedTempTensorBegin=0;
        for(int outer_a=0; outer_a<currentCoreTileALen; outer_a++) {
            for(int outer_r=0; outer_r<currentCoreTileRLen; outer_r++) {

                for(int inner_a=0; inner_a<tilingData->innerACnt; inner_a++) {
                    // 处理256Bytes
                    AscendC::WholeReduceSum(
                        countTempTensor[
                            inner_a
                        ], //dst
                        smallBlock[smallBlockBegin], //src
                        tilingData->mask[inner_a][0], //mask
                        1, //repeatTime
                        1, //dstRepStride
                        1, //srcBlkStride，mask已经确定了
                        1 //srcRepStride
                    );
                    AscendC::WholeReduceSum(
                        countTempTensor[
                            inner_a + tilingData->innerACntAligned
                        ], //dst
                        smallBlock[
                            smallBlockBegin + VECTOR_OP_DATABLOCK_SIZE/sizeof(DTYPE)
                        ], //src
                        tilingData->mask[inner_a][1], //mask
                        1, //repeatTime
                        1, //dstRepStride
                        1, //srcBlkStride，mask已经确定了
                        1 //srcRepStride
                    );
                }

                AscendC::Add(
                    reducedTempTensor[
                        reducedTempTensorBegin
                    ],
                    countTempTensor,
                    countTempTensor[tilingData->innerACntAligned],
                    tilingData->innerACnt
                );

                reducedTempTensorBegin += tilingData->innerACntAligned;
                smallBlockBegin += tilingData->smallBlockInputLenAligned;
            }
        }
        
    }
    
}

// 归约掉核内小块间的R
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::BigReduceA()
{
    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmpReduce.Get<DTYPE>();
    for(int i=0; i<currentCoreTileALen; i++) {

        // 归约R轴，二叉树求和
        for(int d=1; d<currentCoreTileRLen; d*=2) {
            for(int j=0; j<currentCoreTileRLen-d; j+=d) {
                AscendC::LocalTensor<DTYPE> A = reducedTempTensor[
                    (i*currentCoreTileRLen+j) * tilingData->innerACntAligned
                ];
                AscendC::LocalTensor<DTYPE> B = reducedTempTensor[
                    (i*currentCoreTileRLen+j+d) * tilingData->innerACntAligned
                ];
                // A+=B
                AscendC::Add(A, A, B, tilingData->innerACnt);
            }
        }
    }
}

// 结果存放在reducedTempTensor中，长度为n_a * tilingData->innerACntAligned
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ReduceBetweenCore()
{
    size_t blockIdx = GetBlockIdx();
    size_t smallBlockSize = tilingData->n_a * tilingData->innerACntAligned;
    size_t globalMemoryBegin = smallBlockSize*(blockIdx/2);

    // 长度为 n_a*I_a*ceil(K/2)
    AscendC::GlobalTensor<DTYPE> reduceInGlobalMemory = workGlobalMemory[globalMemoryBegin];
    AscendC::LocalTensor<DTYPE> reduceLocalMemory = calcTmpReduce.Get<DTYPE>();

    AscendC::SyncAll();
    if((blockIdx&1) == 0){
        AscendC::DataCopy(reduceInGlobalMemory, reduceLocalMemory, smallBlockSize);
    }

    bool finished = false;

    for(size_t i=1; i<=GetBlockNum(); i<<=1) {
        
        if(i>1) {
            // 搬入
            AscendC::SyncAll();
            if(blockIdx & i) {
                AscendC::DataCopy(
                    reduceLocalMemory,
                    reduceInGlobalMemory,
                    smallBlockSize
                );
            }
        }

        // 搬出
        AscendC::SyncAll();
        if((blockIdx & i)==1 && !finished) {
            AscendC::SetAtomicAdd<DTYPE>();
            AscendC::DataCopy(
                workGlobalMemory[smallBlockSize*((blockIdx-i)/2)],
                reduceLocalMemory,
                smallBlockSize);
            AscendC::DisableDmaAtomic();

            finished = true;
        }
    }

    AscendC::SyncAll();
    if(blockIdx==0) {
        // 搬入
        AscendC::DataCopy(
            reduceLocalMemory,
            reduceInGlobalMemory,
            smallBlockSize
        );
    }
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_REDUCE_H__
