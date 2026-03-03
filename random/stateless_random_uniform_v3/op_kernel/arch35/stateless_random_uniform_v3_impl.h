/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stateless_random_uniform_v3.h"

using namespace StatelessRandom;

template <typename T>
__aicore__ inline void StatelessRandomUniformV3<T>::Init(
    GM_ADDR y, const StatelessRandomUniformV3TilingData* __restrict tilingData, TPipe* pipeIn)
{
    ParseTilingData(tilingData);
    auto blockIdx = GetBlockIdx();
    blockOffSet_ = blockTilingSize_ * blockIdx;

    if (blockIdx == blockNum_ - 1) {
        currBlockTilingSize_ = tailBlockTilingSize_;
    } else {
        currBlockTilingSize_ = blockTilingSize_;
    }

    if (currBlockTilingSize_ < ubTilingSize_) {
        ubTilingSize_ = currBlockTilingSize_;
    }

    outputGm_.SetGlobalBuffer((__gm__ T*)y);
    pipe = pipeIn;
    pipe->InitBuffer(outQueY_, BUFFER_NUM, ROUND_UP32(ubTilingSize_ * sizeof(T)));
    pipe->InitBuffer(philoxQueBuf_, ROUND_UP32(ubTilingSize_ * sizeof(uint32_t)));
}

template <typename T>
__aicore__ inline void StatelessRandomUniformV3<T>::Process()
{
    auto groupCnt = (blockOffSet_ + RESULT_ELEMENT_CNT - 1) / RESULT_ELEMENT_CNT;
    Skip(groupCnt);
    ubLoopCnt_ = (currBlockTilingSize_ + ubTilingSize_ - 1) / ubTilingSize_;
    for (auto idx = 0; idx < ubLoopCnt_; idx++) {
        currUbTilingSize_ = ubTilingSize_;
        if ((idx == ubLoopCnt_ - 1) && (currBlockTilingSize_ % ubTilingSize_ != 0)) {
            currUbTilingSize_ = currBlockTilingSize_ % ubTilingSize_;
        }
        currOffSet_ = blockOffSet_ + idx * ubTilingSize_;
        LocalTensor<uint32_t> philoxRes = philoxQueBuf_.Get<uint32_t>();
        LocalTensor<T> yOutput = outQueY_.AllocTensor<T>();
        PhiloxRandom<10>(
            philoxRes, {key_[0], key_[1]}, {counter_[0], counter_[1], counter_[2], counter_[3]}, currUbTilingSize_);
        DataTypeHandle(yOutput, currUbTilingSize_);
        ScaleRange(yOutput, currUbTilingSize_);
        outQueY_.EnQue(yOutput);
        CopyOut();
        groupCnt = (currUbTilingSize_ + RESULT_ELEMENT_CNT - 1) / RESULT_ELEMENT_CNT;
        Skip(groupCnt);
    }
}

template <typename T>
__aicore__ inline uint32_t StatelessRandomUniformV3<T>::ROUND_UP32(const uint32_t x) const
{
    if (x % BLOCK_SIZE != 0) {
        return (x / BLOCK_SIZE + 1) * BLOCK_SIZE;
    }
    return x;
}

template <typename T>
__aicore__ inline void StatelessRandomUniformV3<T>::ParseTilingData(
    const StatelessRandomUniformV3TilingData* __restrict tilingData)
{
    blockNum_ = tilingData->blockNum;
    blockTilingSize_ = tilingData->blockTilingSize;
    tailBlockTilingSize_ = tilingData->tailBlockTilingSize;
    ubTilingSize_ = tilingData->ubTilingSize;
    for (uint32_t i = 0; i < ALG_KEY_SIZE; i++) {
        key_[i] = tilingData->key[i];
    }
    for (uint32_t i = 0; i < ALG_COUNTER_SIZE; i++) {
        counter_[i] = tilingData->counter[i];
    }
    from_ = tilingData->from;
    to_ = tilingData->to;
    scaleFrom_ = static_cast<T>(from_);
    scaleTo_ = static_cast<T>(to_);
    scaleDiff_ = scaleTo_ - scaleFrom_;
}

template <typename T>
__aicore__ inline void StatelessRandomUniformV3<T>::Skip(const uint64_t count)
{
    const uint32_t countLo = static_cast<uint32_t>(count);
    uint32_t countHi = static_cast<uint32_t>(count >> 32);

    counter_[0] += countLo;
    if (counter_[0] < countLo) {
        ++countHi;
    }
    counter_[1] += countHi;
    if (counter_[1] < countHi) {
        if (++counter_[2] == 0) {
            ++counter_[3];
        }
    }
}

template <typename T>
__aicore__ inline void StatelessRandomUniformV3<T>::DataTypeHandle(LocalTensor<T>& yOutput, const uint32_t calCount)
{
    if constexpr (AscendC::IsSameType<T, half>::value) {
        Uint16ToHalf(yOutput, calCount);
    } else if constexpr (AscendC::IsSameType<T, float>::value) {
        Uint32ToFloat(yOutput, calCount);
    } else if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
        Uint16ToBfloat16(yOutput, calCount);
    }
}

template <typename T>
__aicore__ inline void StatelessRandomUniformV3<T>::ScaleRange(LocalTensor<T>& yOutput, const uint32_t calCount)
{
    T range = scaleDiff_;
    T offset = scaleFrom_;
    uint32_t Count;
    Count = calCount;
    uint16_t looptimes = CeilDiv(static_cast<uint16_t>(Count), INT16_ONE_REPEAT);
    __local_mem__ T* yOutputAddr = (__local_mem__ T*)yOutput.GetPhyAddr();
    __VEC_SCOPE__
    {
        if constexpr (AscendC::IsSameType<T, float>::value) {
            MicroAPI::RegTensor<float> vReg0;
            MicroAPI::RegTensor<float> vReg1;
            MicroAPI::RegTensor<float> vReg2;
            MicroAPI::RegTensor<float> vReg3;
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::Duplicate(vReg1, range, maskAll);
            for (uint16_t i = 0; i < looptimes; i++) {
                uint32_t curCount = (i < looptimes - 1) ? INT32_ONE_REPEAT : Count - i * INT32_ONE_REPEAT;
                uint16_t cnt = static_cast<uint16_t>(curCount);
                MicroAPI::MaskReg curMask = AscendC::MicroAPI::UpdateMask<T>(curCount);
                AscendC::MicroAPI::DataCopy(vReg0, yOutputAddr + i * INT32_ONE_REPEAT);
                AscendC::MicroAPI::Mul(vReg2, vReg0, vReg1, curMask);
                AscendC::MicroAPI::Adds(vReg3, vReg2, offset, curMask);
                AscendC::MicroAPI::DataCopy(yOutputAddr + i * INT32_ONE_REPEAT, vReg3, curMask);
            }
        } else {
            MicroAPI::RegTensor<T> vReg0;
            MicroAPI::RegTensor<float> vReg1;
            MicroAPI::RegTensor<float> vReg2;
            MicroAPI::RegTensor<float> vReg3;
            MicroAPI::RegTensor<float> xFp32Inputvf;
            MicroAPI::RegTensor<T> xFp32Outputvf;
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            float range32 = static_cast<float>(range);
            MicroAPI::Duplicate(vReg1, range32, maskAll);
            float offset32 = static_cast<float>(offset);
            for (uint16_t i = 0; i < looptimes; i++) {
                uint16_t curCount =
                    (i < looptimes - 1) ? INT16_ONE_REPEAT : (static_cast<uint16_t>(Count) - i * INT16_ONE_REPEAT);
                uint32_t cnt = static_cast<uint32_t>(curCount);
                MicroAPI::MaskReg curMask = AscendC::MicroAPI::UpdateMask<float>(cnt);
                AscendC::MicroAPI::DataCopy(vReg0, yOutputAddr + i * INT16_ONE_REPEAT);
                AscendC::MicroAPI::Cast<float, T, castTraitB16ToB32>(xFp32Inputvf, vReg0, curMask);
                AscendC::MicroAPI::Mul(vReg2, xFp32Inputvf, vReg1, curMask);
                AscendC::MicroAPI::Adds(vReg3, vReg2, offset32, curMask);
                AscendC::MicroAPI::Cast<T, float, castTraitB32ToB16>(xFp32Outputvf, vReg3, curMask);
                AscendC::MicroAPI::DataCopy(yOutputAddr + i * INT16_ONE_REPEAT, xFp32Outputvf, curMask);
            }
        }
    }
}

template <typename T>
__aicore__ inline void StatelessRandomUniformV3<T>::CopyOut()
{
    LocalTensor<T> yOutput = outQueY_.DeQue<T>();
    __ubuf__ T* ubPhilox = (__ubuf__ T*)yOutput.GetPhyAddr();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currUbTilingSize_ * sizeof(T));
    DataCopyPad(outputGm_[currOffSet_], yOutput, copyParams);
    outQueY_.FreeTensor(yOutput);
}

template <typename T>
__aicore__ inline void StatelessRandomUniformV3<T>::Uint32ToFloat(LocalTensor<T>& yOutput, const uint32_t calCount)
{
    LocalTensor<uint32_t> philoxRes = philoxQueBuf_.Get<uint32_t>();
    __ubuf__ int32_t* ubPhilox = (__ubuf__ int32_t*)philoxRes.GetPhyAddr();
    __ubuf__ float* ubOut = (__ubuf__ float*)yOutput.GetPhyAddr();
    uint32_t repeatTimes = CeilDiv(calCount, static_cast<uint32_t>(INT32_ONE_REPEAT));

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<int32_t> vReg0;
        MicroAPI::RegTensor<int32_t> vReg1;
        MicroAPI::RegTensor<int32_t> vReg2;
        MicroAPI::RegTensor<int32_t> vReg3;
        MicroAPI::RegTensor<int32_t> vReg4;
        MicroAPI::RegTensor<float> vReg5;
        MicroAPI::RegTensor<float> vReg6;
        MicroAPI::MaskReg mask;

        uint32_t sReg1 = static_cast<uint32_t>(calCount);
        uint32_t sReg2 = static_cast<uint32_t>(0x7fffffu);
        uint32_t exp = static_cast<uint32_t>(127);
        uint32_t sReg3 = exp << 23;

        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::Duplicate<int32_t, MicroAPI::MaskMergeMode::ZEROING>(vReg1, sReg2, maskAll);
        MicroAPI::Duplicate<int32_t, MicroAPI::MaskMergeMode::ZEROING>(vReg3, sReg3, maskAll);
        float sReg4 = static_cast<float>(-1.0);
        int32_t offSet = static_cast<int32_t>(INT32_ONE_REPEAT);
        for (uint16_t i = 0; i < static_cast<uint16_t>(repeatTimes); ++i) {
            mask = MicroAPI::UpdateMask<float>(sReg1);
            MicroAPI::DataCopy<int32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_NORM>(
                vReg0, ubPhilox, offSet);
            MicroAPI::And<int32_t, MicroAPI::MaskMergeMode::ZEROING>(vReg2, vReg0, vReg1, mask);
            MicroAPI::Or<int32_t, MicroAPI::MaskMergeMode::ZEROING>(vReg4, vReg2, vReg3, mask);
            vReg5 = (MicroAPI::RegTensor<float>&)vReg4;
            MicroAPI::Adds<float, float, MicroAPI::MaskMergeMode::ZEROING>(vReg6, vReg5, sReg4, mask);
            MicroAPI::DataCopy<float, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_NORM_B32>(
                ubOut, vReg6, offSet, mask);
        }
    }
}

template <typename T>
__aicore__ inline void StatelessRandomUniformV3<T>::Uint16ToHalf(LocalTensor<T>& yOutput, const uint32_t calCount)
{
    LocalTensor<uint32_t> philoxRes = philoxQueBuf_.Get<uint32_t>();
    __ubuf__ int32_t* ubPhilox = (__ubuf__ int32_t*)philoxRes.GetPhyAddr();
    __ubuf__ half* ubOut = (__ubuf__ half*)yOutput.GetPhyAddr();
    uint32_t repeatTimes = CeilDiv(calCount, static_cast<uint32_t>(INT32_ONE_REPEAT));

    set_ctrl(sbitset0(get_ctrl(), 60));
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<int32_t> vRegT;
        MicroAPI::RegTensor<int16_t> vReg0;
        MicroAPI::RegTensor<int16_t> vReg1;
        MicroAPI::RegTensor<int16_t> vReg2;
        MicroAPI::RegTensor<int16_t> vReg3;
        MicroAPI::RegTensor<int16_t> vReg4;
        MicroAPI::RegTensor<half> vReg5;
        MicroAPI::RegTensor<half> vReg6;
        MicroAPI::MaskReg mask;

        uint32_t sReg1 = static_cast<uint32_t>(calCount);
        uint16_t sReg2 = static_cast<uint16_t>(0x3ffu);
        uint16_t exp = static_cast<uint16_t>(15);
        uint16_t sReg3 = exp << 10;

        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<int32_t>();
        MicroAPI::Duplicate<int16_t, MicroAPI::MaskMergeMode::ZEROING>(vReg1, sReg2, maskAll);
        MicroAPI::Duplicate<int16_t, MicroAPI::MaskMergeMode::ZEROING>(vReg3, sReg3, maskAll);

        half sReg4 = static_cast<half>(-1.0);
        int32_t offset = static_cast<int32_t>(INT32_ONE_REPEAT);

        for (uint16_t i = 0; i < static_cast<uint16_t>(repeatTimes); ++i) {
            mask = MicroAPI::UpdateMask<float>(sReg1);
            MicroAPI::DataCopy<int32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_NORM>(
                vRegT, ubPhilox, offset);
            MicroAPI::Cast<int16_t, int32_t, castTraitTf>(vReg0, vRegT, mask);
            MicroAPI::And<int16_t, MicroAPI::MaskMergeMode::ZEROING>(vReg2, vReg0, vReg1, mask);
            MicroAPI::Or<int16_t, MicroAPI::MaskMergeMode::ZEROING>(vReg4, vReg2, vReg3, mask);
            vReg5 = (MicroAPI::RegTensor<half>&)vReg4;
            MicroAPI::Adds<half, half, MicroAPI::MaskMergeMode::ZEROING>(vReg6, vReg5, sReg4, mask);
            MicroAPI::DataCopy<half, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_PACK_B32>(
                ubOut, vReg6, offset, mask);
        }
    }

    set_ctrl(sbitset1(get_ctrl(), 60));
}

template <typename T>
__aicore__ inline void StatelessRandomUniformV3<T>::Uint16ToBfloat16(LocalTensor<T>& yOutput, const uint32_t calCount)
{
    LocalTensor<uint32_t> philoxRes = philoxQueBuf_.Get<uint32_t>();
    __ubuf__ int32_t* ubPhilox = (__ubuf__ int32_t*)philoxRes.GetPhyAddr();
    __ubuf__ bfloat16_t* ubOut = (__ubuf__ bfloat16_t*)yOutput.GetPhyAddr();
    uint32_t repeatTimes = CeilDiv(calCount, static_cast<uint32_t>(INT32_ONE_REPEAT));

    set_ctrl(sbitset0(get_ctrl(), 60));
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<int32_t> vRegT;
        MicroAPI::RegTensor<int16_t> vReg0;
        MicroAPI::RegTensor<int16_t> vReg1;
        MicroAPI::RegTensor<int16_t> vReg2;
        MicroAPI::RegTensor<int16_t> vReg3;
        MicroAPI::RegTensor<int16_t> vReg4;
        MicroAPI::RegTensor<bfloat16_t> vReg5;
        MicroAPI::RegTensor<bfloat16_t> vReg6;

        uint32_t sReg1 = static_cast<uint32_t>(calCount);
        uint16_t sReg2 = static_cast<uint16_t>(0x7fu);
        uint16_t exp = static_cast<uint16_t>(127);
        uint16_t sReg3 = exp << 7;

        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::Duplicate(vReg1, sReg2, maskAll);
        MicroAPI::Duplicate(vReg3, sReg3, maskAll);
        bfloat16_t sReg4 = static_cast<bfloat16_t>(-1.0);
        MicroAPI::MaskReg mask;
        int32_t offSet = static_cast<int32_t>(INT32_ONE_REPEAT);
        for (uint16_t i = 0; i < static_cast<uint16_t>(repeatTimes); ++i) {
            mask = MicroAPI::UpdateMask<float>(sReg1);
            MicroAPI::DataCopy<int32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_NORM>(
                vRegT, ubPhilox, offSet);
            MicroAPI::Cast<int16_t, int32_t, castTraitTf>(vReg0, vRegT, mask);
            MicroAPI::And<int16_t, MicroAPI::MaskMergeMode::ZEROING>(vReg2, vReg0, vReg1, mask);
            MicroAPI::Or<int16_t, MicroAPI::MaskMergeMode::ZEROING>(vReg4, vReg2, vReg3, mask);
            vReg5 = (MicroAPI::RegTensor<bfloat16_t>&)vReg4;
            MicroAPI::Adds<bfloat16_t, bfloat16_t, MicroAPI::MaskMergeMode::ZEROING>(vReg6, vReg5, sReg4, mask);
            MicroAPI::DataCopy<bfloat16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_PACK_B32>(
                ubOut, vReg6, offSet, mask);
        }
    }
    set_ctrl(sbitset1(get_ctrl(), 60));
}
