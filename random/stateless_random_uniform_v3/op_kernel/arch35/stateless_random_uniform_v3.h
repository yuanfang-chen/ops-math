/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"

namespace StatelessRandom {
using namespace AscendC;

template <typename T>
__aicore__ inline T CeilDiv(const T a, const T b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

template <typename T>
class StatelessRandomUniformV3 {
public:
    __aicore__ inline StatelessRandomUniformV3(){};
    __aicore__ inline void Init(
        GM_ADDR y, const StatelessRandomUniformV3TilingData* __restrict tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const StatelessRandomUniformV3TilingData* __restrict tilingData);
    __aicore__ inline uint32_t ROUND_UP32(const uint32_t x) const;
    __aicore__ inline void Skip(const uint64_t count);
    __aicore__ inline void DataTypeHandle(LocalTensor<T>& yOutput, const uint32_t calCount);
    __aicore__ inline void Uint32ToFloat(LocalTensor<T>& yOutput, const uint32_t calCount);
    __aicore__ inline void Uint16ToHalf(LocalTensor<T>& yOutput, const uint32_t calCount);
    __aicore__ inline void Uint16ToBfloat16(LocalTensor<T>& yOutput, const uint32_t calCount);
    __aicore__ inline void ScaleRange(LocalTensor<T>& yOutput, const uint32_t calCount);
    __aicore__ inline void CopyOut();

private:
    TPipe* pipe;

    static constexpr uint16_t BUFFER_NUM = 2;
    static constexpr uint16_t BLOCK_SIZE = 32;
    static constexpr uint16_t ALG_KEY_SIZE = 2;
    static constexpr uint16_t ALG_COUNTER_SIZE = 4;
    static constexpr uint16_t RESULT_ELEMENT_CNT = 4;
    static constexpr uint32_t INT32_ONE_REPEAT = Ops::Base::GetVRegSize() / sizeof(int32_t);
    static constexpr uint16_t INT16_ONE_REPEAT = Ops::Base::GetVRegSize() / sizeof(uint16_t);

    GlobalTensor<T> outputGm_;
    TBuf<QuePosition::VECCALC> philoxQueBuf_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueY_;

    uint32_t blockNum_ = 0;
    uint32_t blockTilingSize_ = 0;
    uint32_t currBlockTilingSize_ = 0;
    uint32_t tailBlockTilingSize_ = 0;
    uint32_t ubTilingSize_ = 0;
    uint32_t currUbTilingSize_ = 0;
    uint32_t blockOffSet_ = 0;
    uint32_t currOffSet_ = 0;
    uint32_t ubLoopCnt_ = 0;
    uint32_t key_[ALG_KEY_SIZE] = {0};
    uint32_t counter_[ALG_COUNTER_SIZE] = {0};
    float from_ = 0.0;
    float to_ = 0.0;
    T scaleFrom_ = static_cast<T>(0.0);
    T scaleTo_ = static_cast<T>(0.0);
    T scaleDiff_ = static_cast<T>(0.0);

    static constexpr AscendC::MicroAPI::CastTrait castTraitB16ToB32 = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr AscendC::MicroAPI::CastTrait castTraitB32ToB16 = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    static constexpr MicroAPI::CastTrait castTraitTf = {
        MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING};
};
}