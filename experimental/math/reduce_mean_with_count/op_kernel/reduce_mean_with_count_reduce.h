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
    BigReduce(block);
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::CalcMeanWithCount(const Method1Block &block)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX_.DeQue<T>();
    AscendC::LocalTensor<T> countLocal = inputQueueCount_.DeQue<T>();
    AscendC::LocalTensor<T> countSumLocal = inputQueueCountSum_.DeQue<T>();


    // 对齐问题
    const size_t coreUBLen = block.snR * block.snA * tilingData->sf_AlignedToVectorW;

    // 计算结果 x*count/sum
    if constexpr (!std::is_same<T,DTYPE>::value) {
        AscendC::LocalTensor<DTYPE> castTmp1Local = calcTmp1.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> castTmp2Local = calcTmp2.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> castTmp3Local = calcTmp3.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> x_count = calcTmp4.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> x_count_sum = calcTmp5.Get<DTYPE>();

        if constexpr (std::is_same<T, bfloat16_t>::value) {
            AscendC::Cast<DTYPE, T>(castTmp1Local, xLocal, RoundMode::CAST_NONE, coreUBLen);
            AscendC::Cast<DTYPE, T>(castTmp2Local, countLocal, RoundMode::CAST_NONE, coreUBLen);
            AscendC::Cast<DTYPE, T>(castTmp3Local, countSumLocal, RoundMode::CAST_NONE, coreUBLen);
        } else if constexpr (std::is_same<T, half>::value && std::is_same<DTYPE, float>::value) {
            AscendC::Cast<DTYPE, T>(castTmp1Local, xLocal, RoundMode::CAST_NONE, coreUBLen);
            AscendC::Cast<DTYPE, T>(castTmp2Local, countLocal, RoundMode::CAST_NONE, coreUBLen);
            AscendC::Cast<DTYPE, T>(castTmp3Local, countSumLocal, RoundMode::CAST_NONE, coreUBLen);
        } else {
            AscendC::Cast<DTYPE, T>(castTmp1Local, xLocal, RoundMode::CAST_ODD, coreUBLen);
            AscendC::Cast<DTYPE, T>(castTmp2Local, countLocal, RoundMode::CAST_ODD, coreUBLen);
            AscendC::Cast<DTYPE, T>(castTmp3Local, countSumLocal, RoundMode::CAST_ODD, coreUBLen);
        }

        AscendC::Mul(x_count, castTmp1Local, castTmp2Local, coreUBLen);
        AscendC::Div(x_count_sum, x_count, castTmp3Local, coreUBLen);
    } else {
        AscendC::LocalTensor<DTYPE> x_count = calcTmp4.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> x_count_sum = calcTmp5.Get<DTYPE>();
        AscendC::Mul(x_count, xLocal, countLocal, coreUBLen);
        AscendC::Div(x_count_sum, x_count, countSumLocal, coreUBLen);
    }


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
    const size_t outlen = block.snR * block.snA * tilingData->sfa_AlignedToVectorW;

    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmp6.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> x_count_sum = calcTmp5.Get<DTYPE>();
    
    const int32_t sfa = tilingData->sfa[0];
    const int32_t sfa_Aligned = tilingData->sfa_AlignedToVectorW;
    const int32_t sf_Aligned = tilingData->sf_AlignedToVectorW;
    
    if (sf_Aligned <= VECTOR_OP_MASK_LENGTH / sizeof(DTYPE)) {
        ProcessSingleReduce(sfa, sfa_Aligned, sf_Aligned, block);
    } else {
        ProcessDoubleReduce(sfa, sfa_Aligned, sf_Aligned, block);
    }
    PRINTF("sf_Aligned=%d, VECTOR_OP_MASK_LENGTH / sizeof(DTYPE)=%lu\n", sf_Aligned, VECTOR_OP_MASK_LENGTH / sizeof(DTYPE));
    PRINTF("x_count_sum A=%lu, R=%lu\n", block.A, block.R);
    DumpTensor(x_count_sum, __LINE__+20000, sfa_Aligned);
    PRINTF("reducedTempTensor A=%lu, R=%lu, snr=%lu, sna=%lu\n", block.A, block.R, block.snR, block.snA);
    DumpTensor(reducedTempTensor, __LINE__+20000, block.snR*block.snA*sfa_Aligned);

}

// 单次WholeReduceSum处理路径
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ProcessSingleReduce(
    int32_t sfa, int32_t sfa_Aligned, int32_t sf_Aligned, const Method1Block &block)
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
                    &tilingData->mask[innerA][0],                // mask
                    1,                                             // repeatTime
                    1,                                           // dstRepStride
                    1,                                           // srcBlkStride
                    1                                            // srcRepStride
                );
            }
            
            // 更新偏移量
            reducedTempTensorOffset += sfa_Aligned;
            smallBlockOffset += sf_Aligned;
        }
    }
}

// 双次WholeReduceSum处理路径（处理512字节数据块）
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ProcessDoubleReduce(
    int32_t sfa, int32_t sfa_Aligned, int32_t sf_Aligned, const Method1Block &block)
{
    AscendC::LocalTensor<DTYPE> x_count_sum = calcTmp5.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmp6.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> reduceTempTensor2 = calcTmp7.Get<DTYPE>();
    
    // 计算256字节对应的元素数量
    constexpr int32_t kVectorOpDataBlockLen = VECTOR_OP_MASK_LENGTH / sizeof(DTYPE) * 2;
    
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
                    &tilingData->mask[innerA][0],                // mask
                    1,                                             // repeatTime
                    1,                                           // dstRepStride
                    1,                                           // srcBlkStride
                    1                                            // srcRepStride
                );
                if constexpr(sizeof(DTYPE)==2) {
                    // half第二次归约：处理sf_Aligned后256字节，128个元素
                    AscendC::WholeReduceSum(
                        reduceTempTensor2[innerA + sfa_Aligned],                  // dst
                        x_count_sum[smallBlockOffset + kVectorOpDataBlockLen], // src
                        &tilingData->mask[innerA][2],                // mask
                        1,                                             // repeatTime
                        1,                                           // dstRepStride
                        1,                                           // srcBlkStride
                        1                                            // srcRepStride
                    );
                } else if constexpr(sizeof(DTYPE)==4) {
                    // float第二次归约：处理sf_Aligned后256字节，64个元素
                    AscendC::WholeReduceSum(
                        reduceTempTensor2[innerA + sfa_Aligned],                  // dst
                        x_count_sum[smallBlockOffset + kVectorOpDataBlockLen], // src
                        &tilingData->mask[innerA][1],                // mask
                        1,                                             // repeatTime
                        1,                                           // dstRepStride
                        1,                                           // srcBlkStride
                        1                                            // srcRepStride
                    );
                }
            }
            
            // 合并两次归约的结果
            AscendC::Add(
                reducedTempTensor[reducedTempTensorOffset],
                reduceTempTensor2,
                reduceTempTensor2[sfa_Aligned],
                sfa
            );
            
            // 更新偏移量
            reducedTempTensorOffset += sfa_Aligned;
            smallBlockOffset += sf_Aligned;
        }
    }
}

// 归约掉核内小块间的R
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::BigReduce(const Method1Block &block)
{
    LocalTensor<DTYPE> reducedTempTensor = calcTmp6.Get<DTYPE>();
    LocalTensor<DTYPE> lastError = calcTmp4.Get<DTYPE>();
    LocalTensor<DTYPE> nextSum = calcTmp5.Get<DTYPE>();
    
    const auto length = tilingData->sfa[0];

    // for(int a=0; a<block.snA; a++) {

    //     // 归约R轴，二叉树求和
    //     for(int delta_r=1; delta_r<block.snR; delta_r*=2) {
    //         for(int r=0; r<block.snR-delta_r; r+=delta_r*2) {
    //             AscendC::LocalTensor<DTYPE> A = reducedTempTensor[
    //                 (a+r*block.snA) * tilingData->sfa_AlignedToVectorW
    //             ];
    //             AscendC::LocalTensor<DTYPE> B = reducedTempTensor[
    //                 (a+(r+delta_r)*block.snA) * tilingData->sfa_AlignedToVectorW
    //             ];
    //             // A+=B，小块sfa已经在输入时补0
    //             AscendC::Add(A, A, B, tilingData->sfa[0]);
    //         }
    //     }
    // }
    DTYPE zero{0};
    for(int a=0; a<block.snA; a++) {
        AscendC::Duplicate(lastError, zero, tilingData->sfa_AlignedToVectorW);
        LocalTensor<DTYPE> firstRow = reducedTempTensor[a* tilingData->sfa_AlignedToVectorW];
        for(int r=1; r<block.snR; r++) {
            AscendC::LocalTensor<DTYPE> x = firstRow[r*block.snA * tilingData->sfa_AlignedToVectorW];
            AscendC::Sub(x, x, lastError, length);
            AscendC::Add(nextSum, firstRow, x, length);

            AscendC::Sub(lastError, nextSum, firstRow, length);
            AscendC::Sub(lastError, lastError, x, length);

            AscendC::DataCopy(firstRow, nextSum, length);
        }
    }

    PRINTF("bigReduce A=%lu, R=%lu\n", block.A, block.R);
    DumpTensor(reducedTempTensor, __LINE__+20000, block.snA*tilingData->sfa_AlignedToVectorW);
}

// 结果存放在reducedTempTensor中，长度为n_a * tilingData->innerACntAligned
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ReduceBetweenCore(const Method1Block &block)
{
    const size_t N_A = tilingData->N_a;
    const size_t blockIdx = GetBlockIdx();
    const size_t smallBlockSize = block.snA * tilingData->sfa_AlignedToVectorW;

    bool finished = false;

    AscendC::GlobalTensor<DTYPE> reduceInGlobalMemory = workGlobalMemory[smallBlockSize*(blockIdx/2)];
    AscendC::LocalTensor<DTYPE> accumulatedResult = calcTmp8.Get<DTYPE>();

    // 搬出
    if((blockIdx&1) == 0 && !finished){
        AscendC::DataCopy(reduceInGlobalMemory, accumulatedResult, smallBlockSize);
    }

    // assert blockIdx < availableCores

    for(size_t i=1; i<AscendC::GetBlockNum(); i<<=1) {
        
        // 搬入
        if(i>1 && !finished) {
            if(blockIdx & i) {
                AscendC::DataCopy(
                    accumulatedResult,
                    reduceInGlobalMemory,
                    smallBlockSize
                );
            }
        }
        AscendC::SyncAll();

        // 搬出
        if(!finished) {
            if(blockIdx & i) {
                AscendC::SetAtomicAdd<DTYPE>();
                AscendC::DataCopy(
                    workGlobalMemory[smallBlockSize*((blockIdx-i)/2)],
                    accumulatedResult,
                    smallBlockSize);
                AscendC::SetAtomicNone();

                finished = true;
                // 本核心任务完成

            }
        }
        AscendC::SyncAll();
    }
    

    // 搬入
    if(blockIdx==0) {
        AscendC::DataCopy(
            accumulatedResult,
            reduceInGlobalMemory,
            smallBlockSize
        );
    }
    AscendC::SyncAll();
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::Accumulate(const Method1Block &block) {
    LocalTensor<DTYPE> accumulatedResult = calcTmp8.Get<DTYPE>();
    LocalTensor<DTYPE> lastError = calcTmp9.Get<DTYPE>();
    LocalTensor<DTYPE> nextSum = calcTmp10.Get<DTYPE>();

    LocalTensor<DTYPE> x = calcTmp6.Get<DTYPE>(); //reducedTempTensor

    const auto length = tilingData->sfa_AlignedToVectorW * block.snA;

    AscendC::Sub(x, x, lastError, length);

    AscendC::Add(nextSum, accumulatedResult, x, length);

    AscendC::Sub(lastError, nextSum, accumulatedResult, length);
    AscendC::Sub(lastError, lastError, x, length);

    AscendC::DataCopy(accumulatedResult, nextSum, length);
}


} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_REDUCE_H__
