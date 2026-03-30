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
 * \file reduce_mean_with_count_copy.h
 * \brief Data copy operations for reduce_mean_with_count
 */

#ifndef __REDUCE_MEAN_WITH_COUNT_COPY_H__
#define __REDUCE_MEAN_WITH_COUNT_COPY_H__

#include "reduce_mean_with_count.h"

namespace NsReduceMeanWithCount {

// 搬入数据按 R 为行 A 为列进行存储，便于单个核心Add
// 每行 snA 个大块，每个块对齐至 sF_AlignedToBlockSize
template <typename T, typename DTYPE, int METHOD, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_REDUCE_METHOD>::CopyIn(const WorkBlock &block)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX_.AllocTensor<T>();
    AscendC::LocalTensor<T> countLocal = inputQueueCount_.AllocTensor<T>();
    AscendC::LocalTensor<T> countSumLocal = inputQueueCountSum_.AllocTensor<T>();


    PhysicalAddressBlock inputAddressBlock;

    for (uint64_t r = 0; r < block.snR; r++) {
        for (uint64_t a = 0; a < block.snA; a++) {
            inputAddressBlock = ToPhysicalAddressBlockInput(ARPos{block.A+a, block.R+r}, tilingData);

            DataCopyExtParams dataCopyExtParams{1, static_cast<uint32_t>(inputAddressBlock.len*sizeof(T)), 0, 0, 0};
            uint8_t unaligned = tilingData->sf_AlignedToBlockSizeT-inputAddressBlock.len;
            DataCopyPadExtParams<T> dataCopyPadExtParams{
                unaligned!=0,
                0,                                   // left
                static_cast<uint8_t>(unaligned), // right
                static_cast<T>(0)};

            // T按sf_AlignedToBlockSizeT对齐
            int64_t local_offset =  (r * block.snA + a) * tilingData->sf_AlignedToBlockSizeT;

            AscendC::DataCopyPad(xLocal[local_offset], xGm[inputAddressBlock.begin], dataCopyExtParams, dataCopyPadExtParams);
            AscendC::DataCopyPad(countLocal[local_offset], countGm[inputAddressBlock.begin], dataCopyExtParams, dataCopyPadExtParams);

            dataCopyPadExtParams.paddingValue = static_cast<T>(1);

            AscendC::DataCopyPad(countSumLocal[local_offset], countSumGm[inputAddressBlock.begin], dataCopyExtParams, dataCopyPadExtParams);

        }
    }
    PRINTF("======COPY RESULT======\n");
    PRINTF("x[R=%d, A=%d] == \n", block.R, block.A);
    DumpTensor(xLocal, __LINE__+2110000, tilingData->sf_AlignedToBlockSizeT*block.snR*block.snA);
    PRINTF("count[R=%d, A=%d] == \n", block.R, block.A);
    DumpTensor(countLocal, __LINE__+2110000, tilingData->sf_AlignedToBlockSizeT*block.snR*block.snA);
    PRINTF("count_sum[R=%d, A=%d] == \n", block.R, block.A);
    DumpTensor(countSumLocal, __LINE__+2110000, tilingData->sf_AlignedToBlockSizeT*block.snR*block.snA);
    SyncAll();

    inputQueueX_.EnQue(xLocal);
    inputQueueCount_.EnQue(countLocal);
    inputQueueCountSum_.EnQue(countSumLocal);
}


template <typename T, typename DTYPE, int METHOD, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_REDUCE_METHOD>::CopyOut(const WorkBlock &block)
{
    static_assert(sizeof(T) <= sizeof(DTYPE), "sizeof(T) must less or equal then sizeof(DTYPE)");
    // 转换

    LocalTensor<DTYPE> accumulatedResult = calcTmp8.Get<DTYPE>();

    AscendC::LocalTensor<T> outputLocal = calcTmpOut.Get<T>();
    if constexpr(std::is_same<T,DTYPE>::value) {
        // 相同类型无需转换，但是需要清零
        
        AscendC::Duplicate(outputLocal, static_cast<T>(0), block.snA * tilingData->sfa_AlignedToBlockSizeT);
        AscendC::DataCopy(
            outputLocal,
            accumulatedResult,
            block.snA * tilingData->sfa_AlignedToBlockSize
        );
        // 清空每一行sfa之后的元素
        {
            int i=0;
            const auto sfa = tilingData->sfa[0];
            uint64_t mask[2];
            if constexpr (sizeof(T) == 2) {
                mask[0] = 
                    (
                        tilingData->sfa_AlignedToBlockSizeT<64 ?
                        (1ull<<tilingData->sfa_AlignedToBlockSizeT) :
                        0
                    ) -
                    (
                        sfa<64 ?
                        (1ull<<sfa) :
                        0
                    );
                mask[1] = 
                    (
                        tilingData->sfa_AlignedToBlockSizeT<64 ?
                        1 :
                        (1ull<<(tilingData->sfa_AlignedToBlockSizeT-64))
                    ) -
                    (
                        sfa<64 ?
                        1 :
                        (1ull<<(sfa-64))
                    );
            } else if constexpr (sizeof(T)==4) {
                mask[0] = sfa < 64 ?
                    (-1ull<<sfa) : 0;
                mask[1] = 0;
            }
            static_assert(sizeof(T)==2 || sizeof(T)==4, "Unsupported type");

            for(i=0; i+255 < block.snA; i+=255) {
                AscendC::Duplicate(
                    outputLocal[i*tilingData->sfa_AlignedToBlockSizeT],
                    static_cast<T>(0),
                    mask,
                    255,
                    1,
                    tilingData->sfa_AlignedToBlockSizeT / BLOCK_SIZE
                );
            }
            if(i<block.snA) {
                AscendC::Duplicate(
                    outputLocal[i*tilingData->sfa_AlignedToBlockSizeT],
                    static_cast<T>(0),
                    mask,
                    block.snA-i,
                    1,
                    tilingData->sfa_AlignedToBlockSizeT / BLOCK_SIZE
                );
            }
        }
    } else {
        // 输入保证了每一个块中元素不会超过512字节，因此对齐后sfa不会超过256字节
        // TODO 针对小块非归约情形，设计单独的搬运函数
        // 搬运snA次，每次搬sfa_AlignedToBlockSize，因为T的长度更短，
        // 所以sfa_AlignedToBlockSizeT>=sfa_AlignedToBlockSize，需要在后面补0，
        // 避免影响其他内存
        PRINTF("======OUTPUT RESULT======\n");
        PRINTF("mean[R=%d, A=%d] == \n", block.R, block.A);
        DumpTensor(accumulatedResult, __LINE__+2110000, tilingData->sfa_AlignedToBlockSize*block.snA);
        AscendC::Duplicate(outputLocal, static_cast<T>(0), block.snA * tilingData->sfa_AlignedToBlockSizeT);
        const auto sfa = tilingData->sfa[0];
        {
            int64_t i=0;
            UnaryRepeatParams params{
                1,
                1,
                static_cast<uint8_t>(tilingData->sfa_AlignedToBlockSizeT*sizeof(T)/BLOCK_SIZE),
                static_cast<uint8_t>(tilingData->sfa_AlignedToBlockSize*sizeof(DTYPE)/BLOCK_SIZE)
            };
            for(; i+255 < block.snA; i+=255) {
                AscendC::Cast(
                    outputLocal[i*tilingData->sfa_AlignedToBlockSizeT],
                    accumulatedResult[i*tilingData->sfa_AlignedToBlockSize],
                    RoundMode::CAST_RINT,
                    sfa,
                    255,
                    params
                );
            }
            if(i<block.snA) {
                AscendC::Cast(
                    outputLocal[i*tilingData->sfa_AlignedToBlockSizeT],
                    accumulatedResult[i*tilingData->sfa_AlignedToBlockSize],
                    RoundMode::CAST_RINT,
                    sfa,
                    block.snA-i,
                    params
                );
            }
        }
        PRINTF("meanCast[R=%d, A=%d] == \n", block.R, block.A);
        DumpTensor(outputLocal, __LINE__+2110000, tilingData->sfa_AlignedToBlockSizeT*block.snA);
    }


    // 同步
    
    AscendC::TEventID eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    // 搬出

    DataCopyExtParams dataCopyExtParams{1, 0, 0, 0, 0};
    
    for (int64_t core_a = 0, local_begin = 0; core_a < block.snA; core_a++) {
        PhysicalAddressBlock out = ToPhysicalAddressBlockOutput(block.A+core_a, tilingData);
        dataCopyExtParams.blockLen = out.len*sizeof(T);

        // 避免同核心地址重叠踩踏
        if(out.len < tilingData->sfa_AlignedToBlockSize) {
            PipeBarrier<PIPE_MTE3>();
        }
        
        AscendC::SetAtomicAdd<T>();
        AscendC::DataCopy(yGM[out.begin], outputLocal[local_begin], tilingData->sfa_AlignedToBlockSizeT);
        AscendC::SetAtomicNone();
        
        local_begin += tilingData->sfa_AlignedToBlockSizeT;
    }
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_COPY_H__
