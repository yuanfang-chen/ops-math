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
template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::CopyIn(const WorkBlock &block)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX_.AllocTensor<T>();
    AscendC::LocalTensor<T> countLocal = inputQueueCount_.AllocTensor<T>();
    AscendC::LocalTensor<T> countSumLocal = inputQueueCountSum_.AllocTensor<T>();


    PhysicalAddressBlock inputAddressBlock;

    for (uint64_t r = 0; r < block.snR; r++) {
        for (uint64_t a = 0; a < block.snA; a++) {
            inputAddressBlock = ToPhysicalAddressBlockInput(ARPos{block.A+a, block.R+r}, tilingData);

            DataCopyExtParams dataCopyExtParams{1, static_cast<uint32_t>(inputAddressBlock.len*sizeof(T)), 0, 0, 0};
            uint8_t unaligned = inputAddressBlock.len % (BLOCK_SIZE/sizeof(T));
            uint8_t right_padding = (BLOCK_SIZE/sizeof(T)) - unaligned;
            DataCopyPadExtParams<T> dataCopyPadExtParams{
                unaligned!=0,
                0,                                   // left
                static_cast<uint8_t>(right_padding), // right
                static_cast<T>(0)};

            int64_t local_offset =  (r * block.snA + a) * tilingData->sf_AlignedToBlockSizeT;
            int64_t padded_offset = local_offset + inputAddressBlock.len + right_padding;

            AscendC::DataCopyPad(xLocal[local_offset], xGm[inputAddressBlock.begin], dataCopyExtParams, dataCopyPadExtParams);
            AscendC::DataCopyPad(countLocal[local_offset], countGm[inputAddressBlock.begin], dataCopyExtParams, dataCopyPadExtParams);

            dataCopyPadExtParams.paddingValue = static_cast<T>(1);

            AscendC::DataCopyPad(countSumLocal[local_offset], countSumGm[inputAddressBlock.begin], dataCopyExtParams, dataCopyPadExtParams);

            if(padded_offset < tilingData->sf_AlignedToBlockSizeT) {
                AscendC::Duplicate(xLocal[padded_offset], static_cast<T>(0), tilingData->sf_AlignedToBlockSizeT - padded_offset);
                AscendC::Duplicate(countLocal[padded_offset], static_cast<T>(0), tilingData->sf_AlignedToBlockSizeT - padded_offset);
                AscendC::Duplicate(countSumLocal[padded_offset], static_cast<T>(1), tilingData->sf_AlignedToBlockSizeT - padded_offset);
            }
        }
    }
    PRINTF("======COPY RESULT======\n");
    PRINTF("x[R=%d, A=%d] == \n", block.R, block.A);
    DumpTensor(xLocal, __LINE__+2110000, tilingData->sf_AlignedToBlockSizeT*block.snR*block.snA);
    PRINTF("count[R=%d, A=%d] == \n", block.R, block.A);
    DumpTensor(countLocal, __LINE__+2110000, tilingData->sf_AlignedToBlockSizeT*block.snR*block.snA);
    PRINTF("count_sum[R=%d, A=%d] == \n", block.R, block.A);
    DumpTensor(countSumLocal, __LINE__+2110000, tilingData->sf_AlignedToBlockSizeT*block.snR*block.snA);

    inputQueueX_.EnQue(xLocal);
    inputQueueCount_.EnQue(countLocal);
    inputQueueCountSum_.EnQue(countSumLocal);
}


template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::CopyOut(const WorkBlock &block)
{
    LocalTensor<DTYPE> accumulatedResult = calcTmp8.Get<DTYPE>();
    PRINTF("======OUTPUT RESULT======\n");
    PRINTF("mean[R=%d, A=%d] == \n", block.R, block.A);
    DumpTensor(accumulatedResult, __LINE__+2110000, tilingData->sfa_AlignedToBlockSize*block.snA);

    AscendC::LocalTensor<T> outputLocal = calcTmpOut.AllocTensor<T>();
    // 搬到outputLocal上
    if constexpr(std::is_same<T,DTYPE>::value) {
        // 相同类型无需转换
        AscendC::DataCopy(outputLocal, accumulatedResult, block.snA * tilingData->sfa_AlignedToBlockSize);
    } else {
        // 转换
        // 因为T的长度更短，所以sfa_AlignedToBlockSizeT>=sfa_AlignedToBlockSize
        static_assert(sizeof(T) <= sizeof(DTYPE), "sizeof(T) must less or equal then sizeof(DTYPE)");
        
        const auto sfa = tilingData->sfa[0];
        if constexpr(SMALL_BLOCK_WIDTH == SMALL_BLOCK_WIDTH_1) {
            // 只转换第一列（前256字节）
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
        } else if constexpr(SMALL_BLOCK_WIDTH == SMALL_BLOCK_WIDTH_2) {
            // 需要转换第二列（后256字节）
            int64_t i=0;
            UnaryRepeatParams params{
                1,
                1,
                static_cast<uint8_t>(tilingData->sfa_AlignedToBlockSizeT*sizeof(T)/BLOCK_SIZE),
                static_cast<uint8_t>(tilingData->sfa_AlignedToBlockSize*sizeof(DTYPE)/BLOCK_SIZE)
            };
            for(; i+255 < block.snA; i+=255) {
                // 转换第一列（前256字节）
                AscendC::Cast(
                    outputLocal[i*tilingData->sfa_AlignedToBlockSizeT],
                    accumulatedResult[i*tilingData->sfa_AlignedToBlockSize],
                    RoundMode::CAST_RINT,
                    256/sizeof(T),
                    255,
                    params
                );
                // 转换第二列（后256字节）
                AscendC::Cast(
                    outputLocal[i*tilingData->sfa_AlignedToBlockSizeT],
                    accumulatedResult[i*tilingData->sfa_AlignedToBlockSize],
                    RoundMode::CAST_RINT,
                    sfa-256/sizeof(T),
                    255,
                    params
                );
            }
            if(i<block.snA) {
                AscendC::Cast(
                    outputLocal[i*tilingData->sfa_AlignedToBlockSizeT],
                    accumulatedResult[i*tilingData->sfa_AlignedToBlockSize],
                    RoundMode::CAST_RINT,
                    256/sizeof(T),
                    block.snA-i,
                    params
                );
                // 转换第二列（后256字节）
                AscendC::Cast(
                    outputLocal[i*tilingData->sfa_AlignedToBlockSizeT],
                    accumulatedResult[i*tilingData->sfa_AlignedToBlockSize],
                    RoundMode::CAST_RINT,
                    sfa-256/sizeof(T),
                    block.snA-i,
                    params
                );
            }
        }
    }

    // 清零
    {
        
        int i=0;
        for(i=0; i+255 < block.snA; i+=255) {
            uint64_t mask[2][2] = {
                {tilingData->maskClear[0][0], tilingData->maskClear[0][1]},
                {tilingData->maskClear[1][0], tilingData->maskClear[1][1]},
            };
            // 先清第一列（前256字节）
            AscendC::Duplicate(
                outputLocal[i*tilingData->sfa_AlignedToBlockSizeT],
                static_cast<T>(0),
                mask[0],
                255,
                1,
                static_cast<uint8_t>(tilingData->sfa_AlignedToBlockSizeT*sizeof(T)/BLOCK_SIZE)
            );
            // 再清第二列（后256字节）
            if constexpr(SMALL_BLOCK_WIDTH == SMALL_BLOCK_WIDTH_2) {
                AscendC::Duplicate(
                    outputLocal[i*tilingData->sfa_AlignedToBlockSizeT + 
                        SMALL_BLOCK_SIZE_LOWER/sizeof(T)],
                    static_cast<T>(0),
                    mask[1],
                    255,
                    1,
                    static_cast<uint8_t>(tilingData->sfa_AlignedToBlockSizeT*sizeof(T)/BLOCK_SIZE)
                );
            }
        }
        // 尾块
        if(i<block.snA) {
            uint64_t mask[2][2] = {
                {tilingData->maskClear[0][0], tilingData->maskClear[0][1]},
                {tilingData->maskClear[1][0], tilingData->maskClear[1][1]},
            };
            AscendC::Duplicate(
                outputLocal[i*tilingData->sfa_AlignedToBlockSizeT],
                static_cast<T>(0),
                mask[0],
                block.snA-i,
                1,
                static_cast<uint8_t>(tilingData->sfa_AlignedToBlockSizeT*sizeof(T)/BLOCK_SIZE)
            );
            if constexpr(SMALL_BLOCK_WIDTH == SMALL_BLOCK_WIDTH_2) {
                AscendC::Duplicate(
                    outputLocal[i*tilingData->sfa_AlignedToBlockSizeT + 
                        SMALL_BLOCK_SIZE_LOWER/sizeof(T)],
                    static_cast<T>(0),
                    mask[1],
                    block.snA-i,
                    1,
                    static_cast<uint8_t>(tilingData->sfa_AlignedToBlockSizeT*sizeof(T)/BLOCK_SIZE)
                );
            }
        }
    }
    // PRINTF("meanCast[R=%d, A=%d] == \n", block.R, block.A);
    // DumpTensor(outputLocal, __LINE__+2110000, tilingData->sfa_AlignedToBlockSizeT*block.snA);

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
        if(out.len < tilingData->sfa_AlignedToBlockSizeT) {
            PipeBarrier<PIPE_MTE3>();
        }
        
        // AscendC::SetAtomicAdd<T>();
        // AscendC::DataCopy(yGM[out.begin], outputLocal[local_begin], tilingData->sfa_AlignedToBlockSizeT);
        // AscendC::SetAtomicNone();
        AscendC::DataCopyPad(yGM[out.begin], outputLocal[local_begin], dataCopyExtParams);
        
        local_begin += tilingData->sfa_AlignedToBlockSizeT;
    }
    
    calcTmpOut.FreeTensor(outputLocal);
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_COPY_H__
