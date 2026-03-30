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

static constexpr int VECTOR_OP_MASK_LENGTH = 128;

// 归约单个核心中的UB块，结果存放在reducedTempTensor中
template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::ReduceInsideCore(const WorkBlock &block)
{
}

template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::CalcMeanWithCount(const WorkBlock &block)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX_.DeQue<T>();
    AscendC::LocalTensor<T> countLocal = inputQueueCount_.DeQue<T>();
    AscendC::LocalTensor<T> countSumLocal = inputQueueCountSum_.DeQue<T>();

    const size_t coreUBLen = block.snR * block.snA * tilingData->sf_AlignedToBlockSize;

    // 计算结果 x*count/sum
    if constexpr (!std::is_same<T,DTYPE>::value) {
        // 类型不同，需要转换
        AscendC::LocalTensor<DTYPE> x_count = calcTmp4.Get<DTYPE>();
        AscendC::LocalTensor<DTYPE> x_count_sum = calcTmp5.Get<DTYPE>();

        if constexpr (std::is_same<T, bfloat16_t>::value && std::is_same<DTYPE, half>::value) {
            // bfloat转float特殊处理
            AscendC::LocalTensor<float> castTmp1Local = calcTmp1.Get<float>();
            AscendC::LocalTensor<float> castTmp2Local = calcTmp2.Get<float>();
            AscendC::LocalTensor<float> castTmp3Local = calcTmp3.Get<float>();

            // 复用input内存
            AscendC::LocalTensor<half> xHalfLocal = xLocal.template ReinterpretCast<half>();
            AscendC::LocalTensor<half> countHalfLocal = countLocal.template ReinterpretCast<half>();
            AscendC::LocalTensor<half> countSumHalfLocal = countSumLocal.template ReinterpretCast<half>();
            
            // TODO 想个办法换种写法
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
            
            for (uint64_t r = 0; r < block.snR; r++) {
                for (uint64_t a = 0; a < block.snA; a++) {
                    // 用于计算对齐
                    int64_t local_offsetD =  (r * block.snA + a) * tilingData->sf_AlignedToBlockSize;
                    // 仅用于输入对齐
                    int64_t local_offsetT =  (r * block.snA + a) * tilingData->sf_AlignedToBlockSizeT;
                    if constexpr (
                        (std::is_same<T, half>::value || std::is_same<T, bfloat16_t>::value)
                        && std::is_same<DTYPE, float>::value
                    ) 
                    {
                        // half或bfloat16_t转float需要用CAST_NONE
                        AscendC::Cast<DTYPE, T>(castTmp1Local[local_offsetD], xLocal[local_offsetT], RoundMode::CAST_NONE, tilingData->sf_AlignedToBlockSize);
                        AscendC::Cast<DTYPE, T>(castTmp2Local[local_offsetD], countLocal[local_offsetT], RoundMode::CAST_NONE, tilingData->sf_AlignedToBlockSize);
                        AscendC::Cast<DTYPE, T>(castTmp3Local[local_offsetD], countSumLocal[local_offsetT], RoundMode::CAST_NONE, tilingData->sf_AlignedToBlockSize);
                    } else {
                        // 其他的用四舍六入五成双取整
                        AscendC::Cast<DTYPE, T>(castTmp1Local[local_offsetD], xLocal[local_offsetT], RoundMode::CAST_RINT, tilingData->sf_AlignedToBlockSize);
                        AscendC::Cast<DTYPE, T>(castTmp2Local[local_offsetD], countLocal[local_offsetT], RoundMode::CAST_RINT, tilingData->sf_AlignedToBlockSize);
                        AscendC::Cast<DTYPE, T>(castTmp3Local[local_offsetD], countSumLocal[local_offsetT], RoundMode::CAST_RINT, tilingData->sf_AlignedToBlockSize);
                    }
                }
            }
            // PRINTF("======CAST RESULT======\n");
            // PRINTF("x[R=%d, A=%d] == \n", block.R, block.A);
            // DumpTensor(castTmp1Local, __LINE__+2110000, coreUBLen);
            // PRINTF("count[R=%d, A=%d] == \n", block.R, block.A);
            // DumpTensor(castTmp2Local, __LINE__+2110000, coreUBLen);
            // PRINTF("count_sum[R=%d, A=%d] == \n", block.R, block.A);
            // DumpTensor(castTmp3Local, __LINE__+2110000, coreUBLen);

            // 直接用elementwise计算，不管形状
            AscendC::Mul(x_count, castTmp1Local, castTmp2Local, coreUBLen);
            AscendC::Div(x_count_sum, x_count, castTmp3Local, coreUBLen);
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
// 当sfa==1时，小块全为R维度，
// 当sf <= VECTOR_OP_MASK_LENGTH时，使用单次WholeReduceSum
// 否则使用两次WholeReduceSum处理512字节数据块
// 当sfa>1时，小块存在A维度，直接使用WholeReduceSum精度较差，需要聚集为连续的数字
template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::SmallReduce(const WorkBlock &block)
{
    if constexpr(SMALL_REDUCE_METHOD==SMALL_REDUCE_METHOD_FULL_REDUCE) {
        if constexpr(SMALL_BLOCK_WIDTH == SMALL_BLOCK_WIDTH_1) {
            ProcessSingleReduce(block);
        } else {
            ProcessDoubleReduce(block);
        }
    } else if constexpr(SMALL_REDUCE_METHOD==SMALL_REDUCE_METHOD_GATHER) {
        ProcessGatherReduce(block);
    } else if constexpr(SMALL_REDUCE_METHOD==SMALL_REDUCE_METHOD_NO_REDUCE) {
        // TODO 直接复制到x1Local中
        // AscendC::DataCopy(outputLocal, accumulatedResult, block.snA * tilingData->sfa_AlignedToBlockSize);
    }
    static_assert(
        SMALL_REDUCE_METHOD == SMALL_REDUCE_METHOD_FULL_REDUCE ||
        SMALL_REDUCE_METHOD == SMALL_REDUCE_METHOD_GATHER ||
        SMALL_REDUCE_METHOD == SMALL_REDUCE_METHOD_NO_REDUCE,
        "Unsupported small reduce method"
    );
}


// 单次WholeReduceSum处理路径
template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::ProcessSingleReduce(const WorkBlock &block)
{
    const size_t sf_aligned = tilingData->sf_AlignedToBlockSize;
    const size_t sfa_aligned = tilingData->sfa_AlignedToBlockSize;
    // sna*snr*sf_aligned
    AscendC::LocalTensor<DTYPE> x0Local = calcTmp5.Get<DTYPE>();

    // sna*snr*sfa_aligned
    AscendC::LocalTensor<DTYPE> x1Local = calcTmp6.Get<DTYPE>();

    AscendC::Duplicate(x1Local, static_cast<DTYPE>(0), block.snA * block.snR * sfa_aligned);

    for (int32_t i = 0; i < block.snR; i++) {
        for (int32_t j = 0; j < block.snA; j++) {
            size_t x0_offset = (i*block.snA+j)*sf_aligned;
            size_t x1_offset = (i*block.snA+j)*sfa_aligned;

            AscendC::WholeReduceSum<DTYPE>(
                x1Local[x1_offset],                        // dst
                x0Local[x0_offset],                        // src
                tilingData->sf[0],                         // mask
                1,                                         // repeatTime
                1,                                         // dstRepStride
                1,                                         // srcBlkStride
                8                                          // srcRepStride
            );
        }
    }
}


// 双次WholeReduceSum处理路径（处理512字节数据块）
template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::ProcessDoubleReduce(const WorkBlock &block)
{
    const size_t sf_aligned = tilingData->sf_AlignedToBlockSize;
    const size_t sfa_aligned = tilingData->sfa_AlignedToBlockSize;

    // sna*snr*sf_aligned
    AscendC::LocalTensor<DTYPE> x0Local = calcTmp5.Get<DTYPE>();

    // sna*snr*sfa_aligned
    AscendC::LocalTensor<DTYPE> x1Local = calcTmp6.Get<DTYPE>();

    AscendC::Duplicate(x1Local, static_cast<DTYPE>(0), block.snA * block.snR * sfa_aligned);
    
    // 计算256字节对应的元素数量
    constexpr int32_t kVectorOpDataBlockLen = VECTOR_OP_MASK_LENGTH / sizeof(DTYPE) * 2;
    
    for (int32_t i = 0; i < block.snR; i++) {
        for (int32_t j = 0; j < block.snA; j++) {
            size_t x0_offset = (i*block.snA+j)*sf_aligned;
            size_t x1_offset = (i*block.snA+j)*sfa_aligned;

            bool isIncomplete = IsBlockIncomplete(
                ARPos{block.A+j, block.R+i}, tilingData
            );

            size_t sf = tilingData->sf[isIncomplete];

            AscendC::Add(
                x0Local[x0_offset],
                x0Local[x0_offset],
                x0Local[x0_offset+kVectorOpDataBlockLen],
                sf-kVectorOpDataBlockLen
            );
            AscendC::WholeReduceSum(
                x1Local[x1_offset],                          // dst
                x0Local[x0_offset],                          // src
                kVectorOpDataBlockLen,                       // mask
                1,                                           // repeatTime
                1,                                           // dstRepStride
                1,                                           // srcBlkStride
                8                                            // srcRepStride
            );
        }
    }
}

// 小块大小最大是512B，如果sfa!=1，说明sfr<=512/sizeof(half)=256
// 小块中的R轴元素最多256B，因此可以先Gather后reduce
template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::ProcessGatherReduce(const WorkBlock &block)
{
    AscendC::LocalTensor<DTYPE> x0Local = calcTmp5.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> x1Local = calcTmp6.Get<DTYPE>();
    AscendC::LocalTensor<DTYPE> gatheredTempTensor = calcTmp7.Get<DTYPE>();
    AscendC::LocalTensor<uint64_t> gatherMaskTensor = calcTmp11.Get<uint64_t>();

    size_t reducedTempTensorOffset = 0;
    size_t smallBlockOffset = 0;

    uint64_t maskR[4] = {tilingData->maskR[0], tilingData->maskR[1], tilingData->maskR[2], tilingData->maskR[3]};
    uint64_t maskA[4] = {tilingData->maskA[0]^1, tilingData->maskA[1], tilingData->maskA[2], tilingData->maskA[3]};
    uint64_t lastk=0;
    for (int32_t innerA = 0; innerA < tilingData->sfa_AlignedToBlockSize; ++innerA) {
        gatherMaskTensor.SetValue(0, maskR[0]);
        gatherMaskTensor.SetValue(1, maskR[1]);
        gatherMaskTensor.SetValue(2, maskR[2]);
        gatherMaskTensor.SetValue(3, maskR[3]);

        for (int32_t r = 0; r < block.snR; r++) {
            for (int32_t a = 0; a < block.snA; a++) {
                reducedTempTensorOffset = 
                    r * block.snA * tilingData->sfa_AlignedToBlockSize +
                    a * tilingData->sfa_AlignedToBlockSize;
                smallBlockOffset =
                    r * block.snA * tilingData->sf_AlignedToBlockSize +
                    a * tilingData->sf_AlignedToBlockSize;
                uint64_t gathered_cnt = 0;
                if constexpr(std::is_same<DTYPE, float>::value) {
                    AscendC::GatherMask(
                        gatheredTempTensor,
                        x0Local[smallBlockOffset],
                        gatherMaskTensor.ReinterpretCast<uint32_t>(),
                        true,
                        static_cast<uint32_t>(tilingData->sf[0]),
                        GatherMaskParams{1, 1, 0, 0},
                        gathered_cnt
                    );
                } else if constexpr(std::is_same<DTYPE, half>::value || std::is_same<DTYPE, bfloat16_t>::value) {
                    AscendC::GatherMask(
                        gatheredTempTensor,
                        x0Local[smallBlockOffset],
                        gatherMaskTensor.ReinterpretCast<uint16_t>(),
                        true,
                        static_cast<uint32_t>(tilingData->sf[0]),
                        GatherMaskParams{1, 1, 0, 0},
                        gathered_cnt
                    );
                }

                constexpr int32_t kVectorOpDataBlockLen = VECTOR_OP_MASK_LENGTH / sizeof(DTYPE) * 2;
                if(gathered_cnt>0) {
                    AscendC::WholeReduceSum<DTYPE>(
                        x1Local[reducedTempTensorOffset + innerA],        // dst
                        gatheredTempTensor,                               // src
                        gathered_cnt,                                    // mask
                        1,                                         // repeatTime
                        1,                                       // dstRepStride
                        1,                                       // srcBlkStride
                        1                                        // srcRepStride
                    );
                }
            }
        }

        // TODO 放在tiling中计算
        // 左移mask
        for(int i=0; i<4; i++) {
            int64_t k_local = static_cast<int64_t>(AscendC::ScalarGetSFFValue<1>(maskA[i]));
            if(k_local>0) {
                uint64_t now = i*64 + k_local;
                uint64_t k = now-lastk;
                lastk = now;

                maskA[i] ^= 1ull << k_local;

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
    // PRINTF("======GATHER REDUCE RESULT======\n");
    // PRINTF("x1Local[R=%d, A=%d] == \n", block.R, block.A);
    // DumpTensor(x1Local, __LINE__+2110000, block.snR * block.snA * tilingData->sfa_AlignedToBlockSize);
}



// 归约掉核内小块间的R
template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::BigReduce(const WorkBlock &block)
{
    LocalTensor<DTYPE> x1Local = calcTmp6.Get<DTYPE>();
    LocalTensor<DTYPE> lastError = calcTmp4.Get<DTYPE>();
    LocalTensor<DTYPE> nextSum = calcTmp5.Get<DTYPE>();
    
    const auto length = tilingData->sfa[0];
    const auto sfa_aligned = tilingData->sfa_AlignedToBlockSize;

    DTYPE zero{0};
    for(int a=0; a<block.snA; a++) {
        AscendC::Duplicate(lastError, zero, sfa_aligned);
        LocalTensor<DTYPE> firstRow = x1Local[a* sfa_aligned];
        for(int r=1; r<block.snR; r++) {
            AscendC::LocalTensor<DTYPE> x = x1Local[a* sfa_aligned + r*block.snA * sfa_aligned];
            AscendC::Sub(x, x, lastError, length);
            AscendC::Add(nextSum, firstRow, x, length);

            AscendC::Sub(lastError, nextSum, firstRow, length);
            AscendC::Sub(lastError, lastError, x, length);

            AscendC::DataCopy(firstRow, nextSum, sfa_aligned);
        }
    }
}

// 结果存放在reducedTempTensor中，长度为sn_a * tilingData->innerACntAligned
template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::ReduceBetweenCore(const WorkBlock &block)
{
    const size_t N_A = tilingData->N_a;
    const size_t blockIdx = AscendC::GetBlockIdx();
    const size_t smallBlockSize = block.snA * tilingData->sfa_AlignedToBlockSize;

    bool finished = false;

    AscendC::GlobalTensor<DTYPE> reduceInGlobalMemory = workGlobalMemory[smallBlockSize*(blockIdx/2)];
    AscendC::LocalTensor<DTYPE> accumulatedResult = calcTmp8.Get<DTYPE>();

    // 等待累加计算完成
    AscendC::TEventID eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    // 搬出
    if((blockIdx&1) == 0){
        AscendC::DataCopy(reduceInGlobalMemory, accumulatedResult, smallBlockSize);
    }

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

                // 本核心任务完成
                finished = true;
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

template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::Accumulate(const WorkBlock &block) {
    LocalTensor<DTYPE> accumulatedResult = calcTmp8.Get<DTYPE>();
    LocalTensor<DTYPE> x = calcTmp6.Get<DTYPE>(); //reducedTempTensor
    const auto length = tilingData->sfa_AlignedToBlockSize * block.snA;

    AscendC::Add(accumulatedResult, accumulatedResult, x, length);
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_REDUCE_H__
