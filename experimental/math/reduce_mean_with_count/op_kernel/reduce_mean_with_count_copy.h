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
// 每行 s_nA 个大块，每个块对齐至 sF_AlignedToVectorW
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::CopyInA(const Method1Block &block)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX_.AllocTensor<T>();
    AscendC::LocalTensor<T> countLocal = inputQueueCount_.AllocTensor<T>();
    AscendC::LocalTensor<T> countSumLocal = inputQueueCountSum_.AllocTensor<T>();

    ARPos inputPos = toARPos(block, tilingData->method1BlockAxis, tilingData->n_r);

    PhysicalAddressBlock inputAddressBlock, storageAddressBlock;

    for (uint64_t r = 0; r < block.snR; r++) {
        for (uint64_t a = 0; a < block.snA; a++) {
            inputAddressBlock = toPhysicalAddressBlockInput(ARPos{inputPos.A+a, inputPos.R+r}, tilingData->arsFAxis);
            storageAddressBlock = toPhysicalAddressBlockStorage(ARPos{a,r}, block.snA, tilingData->arsFAxis);

            CopyInSmallBlock(
                xLocal,
                countLocal,
                countSumLocal,
                inputAddressBlock.begin,
                storageAddressBlock.begin,
                storageAddressBlock.len,
                tilingData->arsFAxis.sf_AlignedToVectorW
            );
        }
    }

    inputQueueX_.EnQue(xLocal);
    inputQueueCount_.EnQue(countLocal);
    inputQueueCountSum_.EnQue(countSumLocal);
}

// 将 GM 中的小块 复制到localtensor中
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::CopyInSmallBlock(
    AscendC::LocalTensor<T>& x,
    AscendC::LocalTensor<T>& count,
    AscendC::LocalTensor<T>& count_sum,
    int64_t GM_offset, int64_t local_offset, int64_t local_len, int64_t sfAligned)
{
    DataCopyExtParams dataCopyExtParams{1, static_cast<uint32_t>(local_len*sizeof(T)), 0, 0, 0};
    uint8_t unaligned = local_len % (VECTOR_SIZE_W / sizeof(T));
    uint8_t right_padding = unaligned ? VECTOR_SIZE_W / sizeof(T) - unaligned : 0;
    DataCopyPadExtParams<T> dataCopyPadExtParams{
        unaligned!=0,
        0,                                   // left
        static_cast<uint8_t>(right_padding), // right
        static_cast<T>(0)};

    AscendC::DataCopyPad(x[local_offset], xGm[GM_offset], dataCopyExtParams, dataCopyPadExtParams);
    AscendC::DataCopyPad(count[local_offset], countGm[GM_offset], dataCopyExtParams, dataCopyPadExtParams);

    dataCopyPadExtParams.paddingValue = static_cast<T>(1);

    AscendC::DataCopyPad(count_sum[local_offset], countSumGm[GM_offset], dataCopyExtParams, dataCopyPadExtParams);

    if (local_len + right_padding < sfAligned) {
        size_t len1 =  local_len + right_padding;
        size_t len2 = sfAligned - len1;
        size_t begin = local_offset + len1;
        AscendC::Duplicate<T>(x[begin], 0, len2);
        AscendC::Duplicate<T>(count[begin], 0, len2);
        AscendC::Duplicate<T>(count_sum[begin], 1, len2);
    }
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::Accumulate(const Method1Block &block) {
    LocalTensor<DTYPE> accumulatedResult = calcTmp8.Get<DTYPE>();
    LocalTensor<DTYPE> reducedTempTensor = calcTmp6.Get<DTYPE>();

    uint64_t dst_begin = 0, src_begin = 0;
    for (int64_t core_a = 0; core_a < block.snA; core_a++) {
        AscendC::Add(accumulatedResult[dst_begin], accumulatedResult[dst_begin], reducedTempTensor[src_begin], tilingData->arsFAxis.sfa[0]);
        dst_begin += tilingData->arsFAxis.sfa_AlignedToVectorW;
        src_begin += block.snR * tilingData->arsFAxis.sfa_AlignedToVectorW;
    }
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::CopyOutA(const Method1Block &block)
{
    // 转换

    LocalTensor<DTYPE> accumulatedResult = calcTmp8.Get<DTYPE>();

    PRINTF("accumulatedResult A=%lu, R=%lu\n", block.roundA, block.roundR);
    DumpTensor(accumulatedResult, __LINE__+20000, block.snA * tilingData->arsFAxis.sfa_AlignedToVectorW);

    AscendC::LocalTensor<T> outputLocal = outputQueueY_.AllocTensor<T>();
    if constexpr(std::is_same<T,DTYPE>::value) {
        AscendC::DataCopy(outputLocal, accumulatedResult, block.snA * tilingData->arsFAxis.sfa_AlignedToVectorW);
    } else {
        AscendC::Cast(outputLocal, accumulatedResult, RoundMode::CAST_ODD, block.snA * tilingData->arsFAxis.sfa_AlignedToVectorW);
    }
    outputQueueY_.EnQue<T>(outputLocal);

    // 搬出

    outputLocal = outputQueueY_.DeQue<T>();

    size_t pos = toAPos(block, tilingData->method1BlockAxis);
    uint64_t local_begin = 0;
    PhysicalAddressBlock out;
    DataCopyExtParams dataCopyExtParams{1, 0, 0, 0, 0};

    for (int64_t core_a = 0; core_a < block.snA; core_a++, pos++) {
        out = toPhysicalAddressBlockOutput(pos, tilingData->arsFAxis);
        dataCopyExtParams.blockLen = out.len*sizeof(T);
        AscendC::DataCopyPad(yGM[out.begin], outputLocal[local_begin], dataCopyExtParams);
        
        local_begin += tilingData->arsFAxis.sfa_AlignedToVectorW;
    }

    outputQueueY_.FreeTensor(outputLocal);
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_COPY_H__
