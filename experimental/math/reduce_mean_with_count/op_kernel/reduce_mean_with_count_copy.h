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
    int64_t local_offset;

    for (uint64_t r = 0; r < block.snR; r++) {
        for (uint64_t a = 0; a < block.snA; a++) {
            inputAddressBlock = ToPhysicalAddressBlockInput(ARPos{block.A+a, block.R+r}, tilingData);
            local_offset =  (r * block.snA + a) * tilingData->sf_AlignedToBlockSize;

            CopyInSmallBlock(
                xLocal,
                countLocal,
                countSumLocal,
                inputAddressBlock.begin,
                local_offset,
                inputAddressBlock.len,
                tilingData->sf_AlignedToBlockSize
            );
        }
    }

    inputQueueX_.EnQue(xLocal);
    inputQueueCount_.EnQue(countLocal);
    inputQueueCountSum_.EnQue(countSumLocal);
}

// 将 GM 中的小块 复制到localtensor中
template <typename T, typename DTYPE, int METHOD, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_REDUCE_METHOD>::CopyInSmallBlock(
    AscendC::LocalTensor<T>& x,
    AscendC::LocalTensor<T>& count,
    AscendC::LocalTensor<T>& count_sum,
    int64_t GM_offset, int64_t local_offset, int64_t local_len, int64_t sfAligned)
{
    DataCopyExtParams dataCopyExtParams{1, static_cast<uint32_t>(local_len*sizeof(T)), 0, 0, 0};
    uint8_t unaligned = local_len % sfAligned;
    uint8_t right_padding = unaligned ? sfAligned - unaligned : 0;
    DataCopyPadExtParams<T> dataCopyPadExtParams{
        unaligned!=0,
        0,                                   // left
        static_cast<uint8_t>(right_padding), // right
        static_cast<T>(0)};

    AscendC::DataCopyPad(x[local_offset], xGm[GM_offset], dataCopyExtParams, dataCopyPadExtParams);
    AscendC::DataCopyPad(count[local_offset], countGm[GM_offset], dataCopyExtParams, dataCopyPadExtParams);

    dataCopyPadExtParams.paddingValue = static_cast<T>(1);

    AscendC::DataCopyPad(count_sum[local_offset], countSumGm[GM_offset], dataCopyExtParams, dataCopyPadExtParams);
    // PRINTF("local_len = %ld, padded_len = %ld, sfAligned = %ld\n", local_len, local_len + right_padding, sfAligned);
    // if (local_len + right_padding < sfAligned) {
    //     size_t len1 =  local_len + right_padding;
    //     size_t len2 = sfAligned - len1;
    //     size_t begin = local_offset + len1;
    //     AscendC::Duplicate<T>(x[begin], 0, len2);
    //     AscendC::Duplicate<T>(count[begin], 0, len2);
    //     AscendC::Duplicate<T>(count_sum[begin], 1, len2);
    // }

}

template <typename T, typename DTYPE, int METHOD, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_REDUCE_METHOD>::CopyOut(const WorkBlock &block)
{
    // 转换

    LocalTensor<DTYPE> accumulatedResult = calcTmp8.Get<DTYPE>();

    AscendC::LocalTensor<T> outputLocal = calcTmpOut.Get<T>();
    if constexpr(std::is_same<T,DTYPE>::value) {
        AscendC::DataCopy(outputLocal, accumulatedResult, block.snA * tilingData->sfa_AlignedToBlockSize);
    } else {
        AscendC::Duplicate(outputLocal, static_cast<T>(0), block.snA * tilingData->sfa_AlignedToBlockSizeT);
        UnaryRepeatParams params{
            1,
            1,
            static_cast<uint8_t>(tilingData->sfa_AlignedToBlockSizeT*sizeof(T)/BLOCK_SIZE),
            static_cast<uint8_t>(tilingData->sfa_AlignedToBlockSize*sizeof(DTYPE)/BLOCK_SIZE)
        };
        AscendC::Cast(
            outputLocal,
            accumulatedResult,
            RoundMode::CAST_RINT,
            tilingData->sfa_AlignedToBlockSize,
            block.snA,
            params
        );
    }
    for (int64_t core_a = 0, local_begin = 0; core_a < block.snA; core_a++) {
        PhysicalAddressBlock out = ToPhysicalAddressBlockOutput(block.A+core_a, tilingData);
        if(out.len%(BLOCK_SIZE/sizeof(T))) {
            uint64_t mask[2] = {(1ul<<(BLOCK_SIZE/sizeof(T)))-(1ul<<(out.len%(BLOCK_SIZE/sizeof(T)))), 0};
            AscendC::Duplicate<T>(outputLocal[local_begin + out.len/(BLOCK_SIZE/sizeof(T))], 0, mask, 1, 1, 1);
        }
        local_begin += tilingData->sfa_AlignedToBlockSize;
    }

    // 搬出
    
    AscendC::TEventID eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);


    DataCopyExtParams dataCopyExtParams{1, 0, 0, 0, 0};
    
    for (int64_t core_a = 0, local_begin = 0; core_a < block.snA; core_a++) {
        PhysicalAddressBlock out = ToPhysicalAddressBlockOutput(block.A+core_a, tilingData);
        dataCopyExtParams.blockLen = out.len*sizeof(T);

        // 清空多余数据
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
