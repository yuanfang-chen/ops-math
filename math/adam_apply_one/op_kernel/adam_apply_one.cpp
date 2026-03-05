/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adam_apply_one.cpp
 * \brief AdamApplyOne kernel implementation
 */

#include "kernel_operator.h"
#include "kernel_tensor.h"
#include "kernel_utils.h"
#include "arch32/adam_apply_one_tiling_key.h"

constexpr uint32_t TILE_LENGTH = 4096;

namespace {
    constexpr uint32_t EVENT_ID0 = 0;
    constexpr uint32_t EVENT_ID1 = 1;
}

template <typename T>
class KernelAdamApplyOne {
public:
    __aicore__ inline KernelAdamApplyOne() = default;

    __aicore__ inline void Init(
        GM_ADDR input0, GM_ADDR input1, GM_ADDR input2, GM_ADDR input3, GM_ADDR input4,
        GM_ADDR mul0_x, GM_ADDR mul1_x, GM_ADDR mul2_x, GM_ADDR mul3_x, GM_ADDR add2_y,
        GM_ADDR output0, GM_ADDR output1, GM_ADDR output2,
        uint32_t totalLength, uint32_t usedCoreNum, uint32_t singleCoreLength, uint32_t tailLength)
    {
        input0Gm.SetGlobalBuffer((__gm__ T *)input0, totalLength);
        input1Gm.SetGlobalBuffer((__gm__ T *)input1, totalLength);
        input2Gm.SetGlobalBuffer((__gm__ T *)input2, totalLength);
        input3Gm.SetGlobalBuffer((__gm__ T *)input3, totalLength);
        input4Gm.SetGlobalBuffer((__gm__ T *)input4, totalLength);
        mul0_xGm.SetGlobalBuffer((__gm__ T *)mul0_x, totalLength);
        mul1_xGm.SetGlobalBuffer((__gm__ T *)mul1_x, totalLength);
        mul2_xGm.SetGlobalBuffer((__gm__ T *)mul2_x, totalLength);
        mul3_xGm.SetGlobalBuffer((__gm__ T *)mul3_x, totalLength);
        add2_yGm.SetGlobalBuffer((__gm__ T *)add2_y, totalLength);
        output0Gm.SetGlobalBuffer((__gm__ T *)output0, totalLength);
        output1Gm.SetGlobalBuffer((__gm__ T *)output1, totalLength);
        output2Gm.SetGlobalBuffer((__gm__ T *)output2, totalLength);

        this->totalLength = totalLength;
        this->usedCoreNum = usedCoreNum;
        this->singleCoreLength = singleCoreLength;
        this->tailLength = tailLength;

        uint32_t blockIdx = AscendC::GetBlockIdx();
        if (blockIdx < usedCoreNum) {
            offset = blockIdx * singleCoreLength;
            length = (blockIdx == usedCoreNum - 1) ? tailLength : singleCoreLength;
        } else {
            offset = 0;
            length = 0;
        }

        loopCount = length / TILE_LENGTH;
        tailCount = length % TILE_LENGTH;
    }

    __aicore__ inline void Process()
    {
        if (length == 0) {
            return;
        }

        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;

        AscendC::LocalTensor<T> input0LocalPing = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> input1LocalPing = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> input2LocalPing = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> input3LocalPing = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> input4LocalPing = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> mul0_xLocalPing = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> mul1_xLocalPing = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> mul2_xLocalPing = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> mul3_xLocalPing = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> add2_yLocalPing = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> output0LocalPing = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> output1LocalPing = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> output2LocalPing = ubAllocator.Alloc<T, TILE_LENGTH>();

        AscendC::LocalTensor<T> input0LocalPong = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> input1LocalPong = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> input2LocalPong = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> input3LocalPong = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> input4LocalPong = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> mul0_xLocalPong = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> mul1_xLocalPong = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> mul2_xLocalPong = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> mul3_xLocalPong = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> add2_yLocalPong = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> output0LocalPong = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> output1LocalPong = ubAllocator.Alloc<T, TILE_LENGTH>();
        AscendC::LocalTensor<T> output2LocalPong = ubAllocator.Alloc<T, TILE_LENGTH>();

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

        for (uint32_t i = 0; i < loopCount; i++) {
            int32_t eventID = (i % 2 == 0) ? EVENT_ID0 : EVENT_ID1;

            AscendC::LocalTensor<T> &input0Local = (i % 2 == 0) ? input0LocalPing : input0LocalPong;
            AscendC::LocalTensor<T> &input1Local = (i % 2 == 0) ? input1LocalPing : input1LocalPong;
            AscendC::LocalTensor<T> &input2Local = (i % 2 == 0) ? input2LocalPing : input2LocalPong;
            AscendC::LocalTensor<T> &input3Local = (i % 2 == 0) ? input3LocalPing : input3LocalPong;
            AscendC::LocalTensor<T> &input4Local = (i % 2 == 0) ? input4LocalPing : input4LocalPong;
            AscendC::LocalTensor<T> &mul0_xLocal = (i % 2 == 0) ? mul0_xLocalPing : mul0_xLocalPong;
            AscendC::LocalTensor<T> &mul1_xLocal = (i % 2 == 0) ? mul1_xLocalPing : mul1_xLocalPong;
            AscendC::LocalTensor<T> &mul2_xLocal = (i % 2 == 0) ? mul2_xLocalPing : mul2_xLocalPong;
            AscendC::LocalTensor<T> &mul3_xLocal = (i % 2 == 0) ? mul3_xLocalPing : mul3_xLocalPong;
            AscendC::LocalTensor<T> &add2_yLocal = (i % 2 == 0) ? add2_yLocalPing : add2_yLocalPong;
            AscendC::LocalTensor<T> &output0Local = (i % 2 == 0) ? output0LocalPing : output0LocalPong;
            AscendC::LocalTensor<T> &output1Local = (i % 2 == 0) ? output1LocalPing : output1LocalPong;
            AscendC::LocalTensor<T> &output2Local = (i % 2 == 0) ? output2LocalPing : output2LocalPong;

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventID);

            AscendC::DataCopy(input0Local, input0Gm[offset + i * TILE_LENGTH], TILE_LENGTH);
            AscendC::DataCopy(input1Local, input1Gm[offset + i * TILE_LENGTH], TILE_LENGTH);
            AscendC::DataCopy(input2Local, input2Gm[offset + i * TILE_LENGTH], TILE_LENGTH);
            AscendC::DataCopy(input3Local, input3Gm[offset + i * TILE_LENGTH], TILE_LENGTH);
            AscendC::DataCopy(input4Local, input4Gm[offset + i * TILE_LENGTH], TILE_LENGTH);
            AscendC::DataCopy(mul0_xLocal, mul0_xGm[offset + i * TILE_LENGTH], TILE_LENGTH);
            AscendC::DataCopy(mul1_xLocal, mul1_xGm[offset + i * TILE_LENGTH], TILE_LENGTH);
            AscendC::DataCopy(mul2_xLocal, mul2_xGm[offset + i * TILE_LENGTH], TILE_LENGTH);
            AscendC::DataCopy(mul3_xLocal, mul3_xGm[offset + i * TILE_LENGTH], TILE_LENGTH);
            AscendC::DataCopy(add2_yLocal, add2_yGm[offset + i * TILE_LENGTH], TILE_LENGTH);

            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventID);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventID);

            for (uint32_t j = 0; j < TILE_LENGTH; j++) {
                T input0_sq = input0Local[j] * input0Local[j];
                T tmp1 = input0_sq * mul3_xLocal[j];
                T tmp2 = input1Local[j] * mul2_xLocal[j];
                output0Local[j] = tmp1 + tmp2;

                T tmp3 = input2Local[j] * mul0_xLocal[j];
                T tmp4 = input0Local[j] * mul1_xLocal[j];
                output1Local[j] = tmp3 + tmp4;

                T sqrt_val = AscendC::Sqrt(output0Local[j]);
                T tmp_add = sqrt_val + add2_yLocal[j];
                T tmp_div = output1Local[j] / tmp_add;
                T tmp_mul = tmp_div * input4Local[j];
                output2Local[j] = input3Local[j] - tmp_mul;
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventID);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventID);

            AscendC::DataCopy(output0Gm[offset + i * TILE_LENGTH], output0Local, TILE_LENGTH);
            AscendC::DataCopy(output1Gm[offset + i * TILE_LENGTH], output1Local, TILE_LENGTH);
            AscendC::DataCopy(output2Gm[offset + i * TILE_LENGTH], output2Local, TILE_LENGTH);

            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventID);
        }

        if (tailCount > 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);

            AscendC::DataCopy(input0LocalPing, input0Gm[offset + loopCount * TILE_LENGTH], tailCount);
            AscendC::DataCopy(input1LocalPing, input1Gm[offset + loopCount * TILE_LENGTH], tailCount);
            AscendC::DataCopy(input2LocalPing, input2Gm[offset + loopCount * TILE_LENGTH], tailCount);
            AscendC::DataCopy(input3LocalPing, input3Gm[offset + loopCount * TILE_LENGTH], tailCount);
            AscendC::DataCopy(input4LocalPing, input4Gm[offset + loopCount * TILE_LENGTH], tailCount);
            AscendC::DataCopy(mul0_xLocalPing, mul0_xGm[offset + loopCount * TILE_LENGTH], tailCount);
            AscendC::DataCopy(mul1_xLocalPing, mul1_xGm[offset + loopCount * TILE_LENGTH], tailCount);
            AscendC::DataCopy(mul2_xLocalPing, mul2_xGm[offset + loopCount * TILE_LENGTH], tailCount);
            AscendC::DataCopy(mul3_xLocalPing, mul3_xGm[offset + loopCount * TILE_LENGTH], tailCount);
            AscendC::DataCopy(add2_yLocalPing, add2_yGm[offset + loopCount * TILE_LENGTH], tailCount);

            for (uint32_t j = 0; j < tailCount; j++) {
                T input0_sq = input0LocalPing[j] * input0LocalPing[j];
                T tmp1 = input0_sq * mul3_xLocalPing[j];
                T tmp2 = input1LocalPing[j] * mul2_xLocalPing[j];
                output0LocalPing[j] = tmp1 + tmp2;

                T tmp3 = input2LocalPing[j] * mul0_xLocalPing[j];
                T tmp4 = input0LocalPing[j] * mul1_xLocalPing[j];
                output1LocalPing[j] = tmp3 + tmp4;

                T sqrt_val = AscendC::Sqrt(output0LocalPing[j]);
                T tmp_add = sqrt_val + add2_yLocalPing[j];
                T tmp_div = output1LocalPing[j] / tmp_add;
                T tmp_mul = tmp_div * input4LocalPing[j];
                output2LocalPing[j] = input3LocalPing[j] - tmp_mul;
            }

            AscendC::DataCopy(output0Gm[offset + loopCount * TILE_LENGTH], output0LocalPing, tailCount);
            AscendC::DataCopy(output1Gm[offset + loopCount * TILE_LENGTH], output1LocalPing, tailCount);
            AscendC::DataCopy(output2Gm[offset + loopCount * TILE_LENGTH], output2LocalPing, tailCount);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    }

private:
    AscendC::GlobalTensor<T> input0Gm;
    AscendC::GlobalTensor<T> input1Gm;
    AscendC::GlobalTensor<T> input2Gm;
    AscendC::GlobalTensor<T> input3Gm;
    AscendC::GlobalTensor<T> input4Gm;
    AscendC::GlobalTensor<T> mul0_xGm;
    AscendC::GlobalTensor<T> mul1_xGm;
    AscendC::GlobalTensor<T> mul2_xGm;
    AscendC::GlobalTensor<T> mul3_xGm;
    AscendC::GlobalTensor<T> add2_yGm;
    AscendC::GlobalTensor<T> output0Gm;
    AscendC::GlobalTensor<T> output1Gm;
    AscendC::GlobalTensor<T> output2Gm;
    uint32_t totalLength;
    uint32_t usedCoreNum;
    uint32_t singleCoreLength;
    uint32_t tailLength;
    uint32_t offset;
    uint32_t length;
    uint32_t loopCount;
    uint32_t tailCount;
};

extern "C" __aicore__ void adam_apply_one(
    uint32_t blockDim, void *l2ctrl, void *stream,
    uint8_t *input0, uint8_t *input1, uint8_t *input2, uint8_t *input3, uint8_t *input4,
    uint8_t *mul0_x, uint8_t *mul1_x, uint8_t *mul2_x, uint8_t *mul3_x, uint8_t *add2_y,
    uint8_t *output0, uint8_t *output1, uint8_t *output2, uint32_t tilingKey)
{
    auto tilingData = reinterpret_cast<AdamApplyOneTilingData *>(tilingKey);
    
    if (tilingData->dtypeSize == sizeof(half)) {
        KernelAdamApplyOne<half> op;
        op.Init(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x, add2_y,
                output0, output1, output2, tilingData->totalLength, tilingData->usedCoreNum,
                tilingData->singleCoreLength, tilingData->tailLength);
        op.Process();
    } else if (tilingData->dtypeSize == sizeof(float)) {
        KernelAdamApplyOne<float> op;
        op.Init(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x, add2_y,
                output0, output1, output2, tilingData->totalLength, tilingData->usedCoreNum,
                tilingData->singleCoreLength, tilingData->tailLength);
        op.Process();
    } else if (tilingData->dtypeSize == sizeof(bfloat16_t)) {
        KernelAdamApplyOne<bfloat16_t> op;
        op.Init(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x, add2_y,
                output0, output1, output2, tilingData->totalLength, tilingData->usedCoreNum,
                tilingData->singleCoreLength, tilingData->tailLength);
        op.Process();
    }
}
