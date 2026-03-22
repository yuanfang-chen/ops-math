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

    ARPos inputPos = toARPos(block, tilingData->method1BlockAxis);

    PhysicalAddressBlock inputAddressBlock, storageAddressBlock;

    for (uint64_t r = 0; r < block.sn_R; r++) {
        for (uint64_t a = 0; a < block.sn_A; a++) {
            inputAddressBlock = toPhysicalAddressBlockInput(ARPos{inputPos.A+a, inputPos.R+r}, tilingData->arsFAxis);
            storageAddressBlock = toPhysicalAddressBlockStorage(ARPos{a,r}, block.sn_A, tilingData->arsFAxis);

            CopyInSmallBlock(
                xLocal,
                countLocal,
                countSumLocal,
                inputAddressBlock.begin,
                storageAddressBlock.begin,
                storageAddressBlock.len,
                tilingData->arsFAxis.sF_AlignedToVectorW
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
    DataCopyExtParams dataCopyExtParams{1, static_cast<uint32_t>(local_len), 0, 0, 0};
    uint8_t unaligned = local_len % VECTOR_SIZE_W / sizeof(T);
    uint8_t right_padding = unaligned ? VECTOR_SIZE_W / sizeof(T) - local_len : 0;
    DataCopyPadExtParams<T> dataCopyPadExtParams{
        unaligned,
        0,                                   // left
        static_cast<uint8_t>(right_padding), // right
        static_cast<T>(0)};

    AscendC::DataCopyPad(x[local_offset], xGm[GM_offset], dataCopyExtParams, dataCopyPadExtParams);
    AscendC::DataCopyPad(count[local_offset], countGm[GM_offset], dataCopyExtParams, dataCopyPadExtParams);

    dataCopyPadExtParams.paddingValue = static_cast<T>(1);

    AscendC::DataCopyPad(count_sum[local_offset], countSumGm[GM_offset], dataCopyExtParams, dataCopyPadExtParams);

    if (local_len + right_padding < sfAligned) {
        size_t begin = local_offset + local_len + right_padding;
        size_t len = sfAligned - begin;
        if (len > 0) {
            AscendC::Duplicate<T>(x[begin], 0, len);
            AscendC::Duplicate<T>(count[begin], 0, len);
            AscendC::Duplicate<T>(count_sum[begin], 1, len);
        }
    }
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::CopyOutSmallBlock(
    AscendC::LocalTensor<T>& y,
    int64_t GM_offset, int64_t local_offset, int64_t local_len
)
{
    bool incomplete = false;
    int64_t yGMOffset = GetOutGMOffsetByQ(GM_Q_A, incomplete);

    int64_t localBeginPosition = core_a * tilingData->sF_Aligned;
    size_t length = incomplete ? tilingData->sF_Incomplete : tilingData->sF;

    DataCopyExtParams dataCopyExtParams{1, static_cast<uint32_t>(length * sizeof(T)), 0, 0, 0};

    if constexpr (!std::is_same<T, DTYPE>::value) {
        AscendC::LocalTensor<T> castTmp1Local = castTmp1.Get<T>();
        AscendC::Cast(castTmp1Local, reduceLocalMemory, RoundMode::CAST_ODD, length);

        AscendC::SetAtomicAdd<DTYPE>();
        AscendC::DataCopyPad(yGM[yGMOffset], castTmp1Local, dataCopyExtParams);
        AscendC::SetAtomicNone();
    } else {
        AscendC::SetAtomicAdd<DTYPE>();
        AscendC::DataCopyPad(yGM[yGMOffset], reduceLocalMemory, dataCopyExtParams);
        AscendC::SetAtomicNone();
    }
    AscendC::TEventID eventIdMTE3ToMTE2 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::CopyOutA(const Method1Block &block)
{
    ARPos pos = toARPos(block, tilingData->method1BlockAxis);
    PhysicalAddressBlock storage, out;
    AscendC::LocalTensor<DTYPE> reduceLocalMemory = calcTmpReduce.Get<DTYPE>();

    for (int64_t core_a = 0; core_a <= block.sn_A; core_a++, pos.A++) {
        storage = toPhysicalAddressBlockStorageReducedAlignA(pos, tilingData->method1BlockAxis, tilingData->arsFAxis);
        out = toPhysicalAddressBlockOutput(pos, tilingData->arsFAxis);
        CopyOutSmallBlock(reduceLocalMemory, out.begin, storage.begin, storage.len);
    }
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_COPY_H__
