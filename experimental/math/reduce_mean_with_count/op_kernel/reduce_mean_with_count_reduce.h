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
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ReduceInsideCore(const WorkBlock &block)
{
    // 计算mean_with_count
    CalcMeanWithCount(block);

    // 小块归约
    SmallReduce(block);

    // 大块归约
    BigReduce(block);
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::CalcMeanWithCount(const WorkBlock &block)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX_.DeQue<T>();
    AscendC::LocalTensor<T> countLocal = inputQueueCount_.DeQue<T>();
    AscendC::LocalTensor<T> countSumLocal = inputQueueCountSum_.DeQue<T>();


    // 对齐问题
    const size_t coreUBLen = block.snR * tilingData->sn_a * tilingData->sf_AlignedToVectorW;

    // 计算结果 x*count/sum
    if constexpr (!std::is_same<T,DTYPE>::value) {
        AscendC::LocalTensor<DTYPE> x_count = calcTmp4.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> x_count_sum = calcTmp5.Get<DTYPE>();

        if constexpr (std::is_same<T, bfloat16_t>::value && std::is_same<DTYPE, half>::value) {
            // bfloat 特殊处理
            AscendC::LocalTensor<float> castTmp1Local = calcTmp1.Get<float>();
            AscendC::LocalTensor<float> castTmp2Local = calcTmp2.Get<float>();
            AscendC::LocalTensor<float> castTmp3Local = calcTmp3.Get<float>();
            AscendC::LocalTensor<half> xHalfLocal = xLocal.template ReinterpretCast<half>();
            AscendC::LocalTensor<half> countHalfLocal = countLocal.template ReinterpretCast<half>();
            AscendC::LocalTensor<half> countSumHalfLocal = countSumLocal.template ReinterpretCast<half>();
            
            AscendC::Cast<float, bfloat16_t>(castTmp1Local, xLocal, RoundMode::CAST_NONE, coreUBLen);
            AscendC::Cast<float, bfloat16_t>(castTmp2Local, countLocal, RoundMode::CAST_NONE, coreUBLen);
            AscendC::Cast<float, bfloat16_t>(castTmp3Local, countSumLocal, RoundMode::CAST_NONE, coreUBLen);
            AscendC::Cast<half, float>(xHalfLocal, castTmp1Local, RoundMode::CAST_RINT, coreUBLen);
            AscendC::Cast<half, float>(countHalfLocal, castTmp2Local, RoundMode::CAST_RINT, coreUBLen);
            AscendC::Cast<half, float>(countSumHalfLocal, castTmp3Local, RoundMode::CAST_RINT, coreUBLen);

            AscendC::Mul(x_count, xHalfLocal, countHalfLocal, coreUBLen);
            AscendC::Div(x_count_sum, x_count, countSumHalfLocal, coreUBLen);
        } else {
            // 其他转换到对应的DTYPE
            AscendC::LocalTensor<DTYPE> castTmp1Local = calcTmp1.Get<DTYPE>();
            AscendC::LocalTensor<DTYPE> castTmp2Local = calcTmp2.Get<DTYPE>();
            AscendC::LocalTensor<DTYPE> castTmp3Local = calcTmp3.Get<DTYPE>();
            if constexpr (std::is_same<T, half>::value && std::is_same<DTYPE, float>::value) {
                AscendC::Cast<DTYPE, T>(castTmp1Local, xLocal, RoundMode::CAST_NONE, coreUBLen);
                AscendC::Cast<DTYPE, T>(castTmp2Local, countLocal, RoundMode::CAST_NONE, coreUBLen);
                AscendC::Cast<DTYPE, T>(castTmp3Local, countSumLocal, RoundMode::CAST_NONE, coreUBLen);
                AscendC::Mul(x_count, castTmp1Local, castTmp2Local, coreUBLen);
                AscendC::Div(x_count_sum, x_count, castTmp3Local, coreUBLen);
            } else {
                AscendC::Cast<DTYPE, T>(castTmp1Local, xLocal, RoundMode::CAST_RINT, coreUBLen);
                AscendC::Cast<DTYPE, T>(castTmp2Local, countLocal, RoundMode::CAST_RINT, coreUBLen);
                AscendC::Cast<DTYPE, T>(castTmp3Local, countSumLocal, RoundMode::CAST_RINT, coreUBLen);
                AscendC::Mul(x_count, castTmp1Local, castTmp2Local, coreUBLen);
                AscendC::Div(x_count_sum, x_count, castTmp3Local, coreUBLen);
            }
        }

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
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::SmallReduce(const WorkBlock &block)
{
    const size_t outlen = block.snR * tilingData->sn_a * tilingData->sfa_AlignedToVectorW;
    constexpr int32_t kVectorOpDataBlockLen = VECTOR_OP_MASK_LENGTH / sizeof(DTYPE) * 2;

    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmp6.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> x_count_sum = calcTmp5.Get<DTYPE>();
    
    const int32_t sfa = tilingData->sfa[0];
    const int32_t sfa_Aligned = tilingData->sfa_AlignedToVectorW;
    const int32_t sf_Aligned = tilingData->sf_AlignedToVectorW;
    
    // PRINTF("sf_Aligned=%d, kVectorOpDataBlockLen=%d, small_reduce_count=%d sizeof(bfloat16_t)==%u\n", sf_Aligned, kVectorOpDataBlockLen, sf_Aligned<=kVectorOpDataBlockLen?1:2, sizeof(bfloat16_t));
    // PRINTF("x_count_sum[R=%lu][A=%lu]\n", block.R, block.A);
    // DumpTensor(x_count_sum, __LINE__+20000, sf_Aligned);
    if(sfa==1) {
        if (sf_Aligned <= kVectorOpDataBlockLen) {
            ProcessSingleReduce(sfa, sfa_Aligned, sf_Aligned, block);
        } else {
            ProcessDoubleReduce(sfa, sfa_Aligned, sf_Aligned, block);
        }
    } else {
        ProcessGatherReduce(sfa, sfa_Aligned, sf_Aligned, block);
    }
    // PRINTF("reducedTempTensor[R=%lu:%lu][A=%lu:%lu]\n", block.R, block.R+block.snR, block.A, block.A+block.snA);
    // DumpTensor(reducedTempTensor, __LINE__+20000, block.snR * block.snA * sfa_Aligned);
    
}


// 先Gather后reduce
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ProcessGatherReduce(
    int32_t sfa, int32_t sfa_Aligned, int32_t sf_Aligned, const WorkBlock &block)
{
    AscendC::LocalTensor<DTYPE> x_count_sum = calcTmp5.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> reducedTempTensor = calcTmp6.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> gatheredTempTensor = calcTmp7.Get<DTYPE>();
    AscendC::LocalTensor<uint64_t> gatherMaskTensor = calcTmp11.Get<uint64_t>();


    uint64_t maskR[4] = {tilingData->maskR[0], tilingData->maskR[1], tilingData->maskR[2], tilingData->maskR[3]};
    uint64_t maskA[4] = {tilingData->maskA[0]^1, tilingData->maskA[1], tilingData->maskA[2], tilingData->maskA[3]};
    uint64_t lastk=0;

    // 遍历R维度和A维度的sf小块
    for (int32_t innerA = 0; innerA < sfa; ++innerA) {
        gatherMaskTensor.SetValue(0, maskR[0]);
        gatherMaskTensor.SetValue(1, maskR[1]);
        gatherMaskTensor.SetValue(2, maskR[2]);
        gatherMaskTensor.SetValue(3, maskR[3]);

        for (int32_t r = 0; r < block.snR; r++) {
            for (int32_t a = 0; a < block.snA; a++) {
                size_t smallBlockOffset = r*tilingData->sn_a * tilingData->sf_AlignedToVectorW + a * tilingData->sf_AlignedToVectorW;
                size_t reducedTempTensorOffset = innerA + r*tilingData->sn_a * tilingData->sfa_AlignedToVectorW + a * tilingData->sfa_AlignedToVectorW;
                uint64_t gathered_cnt;
                if constexpr(std::is_same<DTYPE, float>::value) {
                    AscendC::GatherMask(gatheredTempTensor, x_count_sum[smallBlockOffset], gatherMaskTensor.ReinterpretCast<uint32_t>(), true, static_cast<uint32_t>(tilingData->sf[0]), GatherMaskParams{1, 1, 0, 0}, gathered_cnt);
                } else if constexpr(std::is_same<DTYPE, half>::value || std::is_same<DTYPE, bfloat16_t>::value) {
                    AscendC::GatherMask(gatheredTempTensor, x_count_sum[smallBlockOffset], gatherMaskTensor.ReinterpretCast<uint16_t>(), true, static_cast<uint32_t>(tilingData->sf[0]), GatherMaskParams{1, 1, 0, 0}, gathered_cnt);
                }

                // PRINTF("gatherMask[A=%lu][R=%lu][innerA=%d]\n", block.A+a, block.R+r, innerA);
                // DumpTensor(gatherMaskTensor, __LINE__+20000, 4);
                // PRINTF("gatheredTempTensor[A=%lu][R=%lu][innerA=%d]\n", block.A+a, block.R+r, innerA);
                // DumpTensor(gatheredTempTensor, __LINE__+20000, gathered_cnt);

                constexpr int32_t kVectorOpDataBlockLen = VECTOR_OP_MASK_LENGTH / sizeof(DTYPE) * 2;

                AscendC::WholeReduceSum<DTYPE>(
                    reducedTempTensor[reducedTempTensorOffset],  // dst
                    gatheredTempTensor,                        // src
                    gathered_cnt,        // mask
                    1,                                             // repeatTime
                    1,                                           // dstRepStride
                    1,                                           // srcBlkStride
                    1                                            // srcRepStride
                );
                // PRINTF("gatheredSum(reducedTempTensor[A=%lu][R=%lu][innerA=%d])\n", block.A+a, block.R+r, innerA);
                // DumpTensor(reducedTempTensor[reducedTempTensorOffset-innerA], __LINE__+20000, sfa_Aligned);
                
            }
        }

        for(int i=0; i<4; i++) {
            int64_t k_local = static_cast<int64_t>(AscendC::ScalarGetSFFValue<1>(maskA[i]));
            if(k_local>0) {
                uint64_t now = i*64 + k_local;
                uint64_t k = now-lastk;
                lastk = now;

                // PRINTF("maskA = %lx|%lx|%lx|%lx A=%lu, R=%lu\n", maskA[3], maskA[2], maskA[1], maskA[0], block.A, block.R);
                // PRINTF("SHIFT LEFT %lu A=%lu, R=%lu\n", k, block.A, block.R);

                maskA[i] ^= 1ull << k_local;
                // PRINTF("xored maskA = %lx|%lx|%lx|%lx A=%lu, R=%lu\n", maskA[3], maskA[2], maskA[1], maskA[0], block.A, block.R);

                uint64_t k_blocks = k/64;
                uint64_t k_rem = k%64;
                uint64_t inv_k = 64 - k_rem;
                uint32_t maxLen = tilingData->sf[0];


                for(unsigned j=4; 0<j--; ) {
                    uint64_t new_mask=0;
                    if(j>=k_blocks) {
                            new_mask = maskR[j-k_blocks] << k_rem;
                    }
                    if(j>=k_blocks+1 && k_rem>0) {
                            new_mask |= maskR[j-k_blocks-1] >> inv_k;
                    }
                    uint64_t mask2 = maxLen<64 ? (maxLen>0 ? (1ULL << maxLen)-1 : 0ULL) : -1ULL;
                    maxLen-=64;
                    maskR[j] = new_mask & mask2;
                }

                break;
            }
        }
    }
}

// 单次WholeReduceSum处理路径
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ProcessSingleReduce(
    int32_t sfa, int32_t sfa_Aligned, int32_t sf_Aligned, const WorkBlock &block)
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
                    tilingData->sfr,                                 // mask
                    1,                                             // repeatTime
                    1,                                           // dstRepStride
                    1,                                           // srcBlkStride
                    1                                            // srcRepStride
                );
            }
            
            // 更新偏移量
            smallBlockOffset += sf_Aligned;
            reducedTempTensorOffset += sfa_Aligned;
        }
    }
}

// 双次WholeReduceSum处理路径（处理512字节数据块）
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ProcessDoubleReduce(
    int32_t sfa, int32_t sfa_Aligned, int32_t sf_Aligned, const WorkBlock &block)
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
                    kVectorOpDataBlockLen,                // mask
                    1,                                             // repeatTime
                    1,                                           // dstRepStride
                    1,                                           // srcBlkStride
                    1                                            // srcRepStride
                );
            // PRINTF("reducedTempTensor1 A=%lu, R=%lu, innerA=%d\n", block.A, block.R, innerA);
            // DumpTensor(reduceTempTensor2, __LINE__+20000, sfa_Aligned);
                    // float第二次归约：处理sf_Aligned后256字节，64个元素
                    AscendC::WholeReduceSum(
                        reduceTempTensor2[innerA + sfa_Aligned],                  // dst
                        x_count_sum[smallBlockOffset + kVectorOpDataBlockLen], // src
                        tilingData->sfr-kVectorOpDataBlockLen,                // mask
                        1,                                             // repeatTime
                        1,                                           // dstRepStride
                        1,                                           // srcBlkStride
                        1                                            // srcRepStride
                    );
            // PRINTF("reducedTempTensor2 A=%lu, R=%lu, innerA=%d\n", block.A, block.R, innerA);
            // DumpTensor(reduceTempTensor2[sfa_Aligned], __LINE__+20000, sfa_Aligned);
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
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::BigReduce(const WorkBlock &block)
{
    LocalTensor<DTYPE> reducedTempTensor = calcTmp6.Get<DTYPE>();
    LocalTensor<DTYPE> lastError = calcTmp4.Get<DTYPE>();
    LocalTensor<DTYPE> nextSum = calcTmp5.Get<DTYPE>();
    
    const auto length = tilingData->sfa[0];
    const auto sfa_aligned = tilingData->sfa_AlignedToVectorW;

    DTYPE zero{0};
    for(int a=0; a<block.snA; a++) {
        AscendC::Duplicate(lastError, zero, sfa_aligned);
        LocalTensor<DTYPE> firstRow = reducedTempTensor[a* sfa_aligned];
        // PRINTF("bigReduce x[0][a=%d], A=%lu, R=%lu, block.snA=%lu, block.snR=%lu\n", a, block.A, block.R, block.snA, block.snR);
        // DumpTensor(firstRow, __LINE__+20000, sfa_aligned);
        for(int r=1; r<block.snR; r++) {
            AscendC::LocalTensor<DTYPE> x = reducedTempTensor[a* sfa_aligned + r*tilingData->sn_a * sfa_aligned];
            // PRINTF("bigReduce x[r=%d][a=%d], A=%lu, R=%lu, block.snA=%lu, block.snR=%lu\n", r, a, block.A, block.R, block.snA, block.snR);
            // DumpTensor(x, __LINE__+20000, sfa_aligned);
            AscendC::Sub(x, x, lastError, length);
            AscendC::Add(nextSum, firstRow, x, length);

            AscendC::Sub(lastError, nextSum, firstRow, length);
            AscendC::Sub(lastError, lastError, x, length);

            AscendC::DataCopy(firstRow, nextSum, sfa_aligned);
        }
    }

    // PRINTF("bigReduce A=%lu, R=%lu, block.snA=%lu\n", block.A, block.R, block.snA);
    // DumpTensor(reducedTempTensor, __LINE__+20000, block.snA*tilingData->sfa_AlignedToVectorW);
}

// 结果存放在reducedTempTensor中，长度为n_a * tilingData->innerACntAligned
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::ReduceBetweenCore(const WorkBlock &block)
{
    const size_t N_A = tilingData->N_a;
    const size_t blockIdx = GetBlockIdx();
    const size_t smallBlockSize = tilingData->sn_a * tilingData->sfa_AlignedToVectorW;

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
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::Accumulate(const WorkBlock &block) {
    LocalTensor<DTYPE> accumulatedResult = calcTmp8.Get<DTYPE>();
    LocalTensor<DTYPE> lastError = calcTmp9.Get<DTYPE>();
    LocalTensor<DTYPE> nextSum = calcTmp10.Get<DTYPE>();

    LocalTensor<DTYPE> x = calcTmp6.Get<DTYPE>(); //reducedTempTensor

    const auto length = tilingData->sfa_AlignedToVectorW * tilingData->sn_a;
    if(block.A>=660) {
        PRINTF("x A=%lu, R=%lu\n", block.A, block.R);
        DumpTensor(x, __LINE__+20000, tilingData->sn_a * tilingData->sfa_AlignedToVectorW);
    }

    AscendC::Sub(x, x, lastError, length);

    AscendC::Add(nextSum, accumulatedResult, x, length);

    AscendC::Sub(lastError, nextSum, accumulatedResult, length);
    AscendC::Sub(lastError, lastError, x, length);

    AscendC::DataCopy(accumulatedResult, nextSum, length);

    
}


} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_REDUCE_H__
