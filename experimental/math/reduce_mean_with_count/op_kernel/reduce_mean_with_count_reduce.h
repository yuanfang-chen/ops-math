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


    // 对齐问题
    const size_t coreUBLen = block.snR * block.snA * tilingData->arsFAxis.sf_AlignedToVectorW;

    // 计算结果 x*count/sum
    if constexpr (!std::is_same<T,DTYPE>::value) {
        AscendC::LocalTensor<DTYPE> castTmp1Local = calcTmp1.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> castTmp2Local = calcTmp2.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> castTmp3Local = calcTmp3.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> x_count = calcTmp4.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> x_count_sum = calcTmp5.Get<DTYPE>();

        AscendC::Cast<DTYPE, T>(castTmp1Local, xLocal, RoundMode::CAST_ODD, coreUBLen);
        AscendC::Cast<DTYPE, T>(castTmp2Local, countLocal, RoundMode::CAST_ODD, coreUBLen);
        AscendC::Cast<DTYPE, T>(castTmp3Local, countSumLocal, RoundMode::CAST_ODD, coreUBLen);

        AscendC::Mul(x_count, castTmp1Local, castTmp2Local, coreUBLen);
        AscendC::Div(x_count_sum, x_count, castTmp3Local, coreUBLen);
    DumpTensor(x_count, __LINE__, coreUBLen);
    DumpTensor(x_count_sum, __LINE__, coreUBLen);
    } else {
        AscendC::LocalTensor<DTYPE> x_count = calcTmp4.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> x_count_sum = calcTmp5.Get<DTYPE>();
        AscendC::Mul(x_count, xLocal, countLocal, coreUBLen);
        AscendC::Div(x_count_sum, x_count, countSumLocal, coreUBLen);
    DumpTensor(x_count, __LINE__, coreUBLen);
    DumpTensor(x_count_sum, __LINE__, coreUBLen);
    }

    DumpTensor(xLocal, 70, coreUBLen);
    DumpTensor(countLocal, 71, coreUBLen);
    DumpTensor(countSumLocal, 72, coreUBLen);

    inputQueueX_.FreeTensor(xLocal);
    inputQueueX_.FreeTensor(countLocal);
    inputQueueX_.FreeTensor(countSumLocal);
}

// 归约掉小块中的R维度
// 将smallBlock中的数据按R维度归约，结果存入reducedTempTensor
// 当sF <= VECTOR_OP_MASK_LENGTH时，使用单次WholeReduceSum
// 否则使用两次WholeReduceSum处理512字节数据块
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::SmallReduce(const Method1Block &block)
{
    AscendC::LocalTensor<DTYPE> x_count_sum = calcTmp5.Get<DTYPE>();
    
    const int32_t sfa = tilingData->arsFAxis.sfa[0];
    const int32_t sfa_Aligned = tilingData->arsFAxis.sfa_AlignedToVectorW;
    const int32_t sf_Aligned = tilingData->arsFAxis.sf_AlignedToVectorW;
    
    if (sf_Aligned <= VECTOR_OP_MASK_LENGTH / sizeof(DTYPE) * 2) {
        ProcessSingleReduce(sfa, sfa_Aligned, sf_Aligned, block);
    } else {
        ProcessDoubleReduce(sfa, sfa_Aligned, sf_Aligned, block);
    }
}

// 单次WholeReduceSum处理路径
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ProcessSingleReduce(
    int32_t sfa, int32_t sfaAligned, int32_t sfAligned, const Method1Block &block)
{
    AscendC::LocalTensor<DTYPE> x_count_sum = calcTmp5.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmp6.Get<DTYPE>();

    size_t reducedTempTensorOffset = 0;
    size_t smallBlockOffset = 0;
    
    // 遍历R维度和A维度的sf小块
    for (int32_t r = 0; r < block.snR; r++) {
        for (int32_t a = 0; a < block.snA; a++) {
            // 对每个inner_a进行归约
            for (int32_t innerA = 0; innerA < sfa; ++innerA) {
                AscendC::WholeReduceSum<DTYPE>(
                    reducedTempTensor[reducedTempTensorOffset + innerA],  // dst
                    x_count_sum[smallBlockOffset],                        // src
                    tilingData->arsFAxis.mask[innerA][0],                // mask
                    1,                                             // repeatTime
                    1,                                           // dstRepStride
                    1,                                           // srcBlkStride
                    1                                            // srcRepStride
                );
            }
            
            // 更新偏移量
            reducedTempTensorOffset += sfaAligned;
            smallBlockOffset += sfAligned;

        }
    }
}

// 双次WholeReduceSum处理路径（处理512字节数据块）
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ProcessDoubleReduce(
    int32_t sfa, int32_t sfaAligned, int32_t sfAligned, const Method1Block &block)
{
    AscendC::LocalTensor<DTYPE> x_count_sum = calcTmp5.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmp6.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> reduceTempTensor2 = calcTmp7.Get<DTYPE>();
    
    // 计算256字节对应的元素数量
    constexpr int32_t kVectorOpDataBlockLen = VECTOR_OP_DATABLOCK_SIZE / sizeof(DTYPE);
    
    size_t reducedTempTensorOffset = 0;
    size_t smallBlockOffset = 0;
    
    // 遍历R维度和A维度的sf小块
    for (int32_t r = 0; r < block.snR; r++) {
        for (int32_t a = 0; a < block.snA; a++) {

            // 对每个inner_a进行归约
            for (int32_t innerA = 0; innerA < sfa; innerA++) {
                // 第一次归约：处理sf_Aligned前256字节
                AscendC::WholeReduceSum(
                    reduceTempTensor2[innerA],                              // dst
                    x_count_sum[smallBlockOffset],                         // src
                    tilingData->arsFAxis.mask[innerA*2][0],                // mask
                    1,                                             // repeatTime
                    1,                                           // dstRepStride
                    1,                                           // srcBlkStride
                    1                                            // srcRepStride
                );
                
                // 第二次归约：处理sf_Aligned后256字节
                AscendC::WholeReduceSum(
                    reduceTempTensor2[innerA + sfaAligned],                  // dst
                    x_count_sum[smallBlockOffset + kVectorOpDataBlockLen], // src
                    tilingData->arsFAxis.mask[innerA*2+1][0],                // mask
                    1,                                             // repeatTime
                    1,                                           // dstRepStride
                    1,                                           // srcBlkStride
                    1                                            // srcRepStride
                );
            }
            
            // 合并两次归约的结果
            AscendC::Add(
                reducedTempTensor[reducedTempTensorOffset],
                reduceTempTensor2,
                reduceTempTensor2[sfaAligned],
                sfa
            );
            
            PRINTF("x_count_sum\n");
            DumpTensor(x_count_sum, __LINE__+20000, sfAligned);
            PRINTF("reducedTempTensor2\n");
            DumpTensor(reduceTempTensor2, __LINE__+20000, sfaAligned*2);
            PRINTF("reducedTempTensor\n");
            DumpTensor(reducedTempTensor, __LINE__+20000, sfa);
            
            // 更新偏移量
            reducedTempTensorOffset += sfaAligned;
            smallBlockOffset += sfAligned;
        }
    }
}

// 归约掉核内小块间的R
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::BigReduceA(const Method1Block &block)
{
    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmp6.Get<DTYPE>();
    for(int i=0; i<block.snA; i++) {

        // 归约R轴，二叉树求和
        for(int delta_j=1; delta_j<block.snR; delta_j*=2) {
            for(int j=0; j<block.snR-delta_j; j+=delta_j) {
                AscendC::LocalTensor<DTYPE> A = reducedTempTensor[
                    (i*block.snR+j) * tilingData->arsFAxis.sfa_AlignedToVectorW
                ];
                AscendC::LocalTensor<DTYPE> B = reducedTempTensor[
                    (i*block.snR+j+delta_j) * tilingData->arsFAxis.sfa_AlignedToVectorW
                ];
                // A+=B
                AscendC::Add(A, A, B, tilingData->arsFAxis.sfa[0]);
            }
        }
    }
}

// 结果存放在reducedTempTensor中，长度为n_a * tilingData->innerACntAligned
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ReduceBetweenCore(const Method1Block &block, uint64_t availableCores)
{
    size_t N_A = tilingData->N_a;
    size_t blockIdx = block.blockIdx;
    size_t smallBlockSize = block.snA * tilingData->arsFAxis.sfa_AlignedToVectorW;

    AscendC::GlobalTensor<DTYPE> reduceInGlobalMemory = workGlobalMemory[smallBlockSize*(blockIdx/2)];
    AscendC::LocalTensor<DTYPE> reduceLocalMemory = calcTmp8.Get<DTYPE>();

    // 搬出
    if((blockIdx&1) == 0){
        AscendC::DataCopy(reduceInGlobalMemory, reduceLocalMemory, smallBlockSize);
    }

    bool finished = false;
    // assert blockIdx < availableCores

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
