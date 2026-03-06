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
 * \file my_apply_adam_w_dag.h
 * \brief my_apply_adam_w dag
 */

#ifndef MY_APPLY_ADAM_W_DAG_H
#define MY_APPLY_ADAM_W_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

namespace MyApplyAdamWDag {
using namespace AscendC;
using namespace Ops::Base;

constexpr uint32_t BUFFER_COUNT = 8;

// AdamW operator DAG definition
// This operator updates var, m, v in-place using AdamW algorithm

// Helper to get scalar value from GM address
template <typename T>
__aicore__ inline T GetScalar(GM_ADDR addr)
{
    return *reinterpret_cast<T*>(addr);
}

// Main compute for float type
template <typename T>
struct MyApplyAdamWOp {
    __aicore__ inline void Process(
        LocalTensor<T>& varLocal, LocalTensor<T>& mLocal, LocalTensor<T>& vLocal,
        LocalTensor<T>& gradLocal, LocalTensor<T>& varOutLocal,
        LocalTensor<T>& mOutLocal, LocalTensor<T>& vOutLocal,
        T lr, T beta1, T beta2, T eps, T weight_decay,
        T beta1_power, T beta2_power,
        uint32_t length)
    {
        // m_new = beta1 * m + (1 - beta1) * grad
        T oneMinusBeta1 = 1 - beta1;
        LocalTensor<T> mTemp = reinterpret_cast<T*>(pipe->GetL1Buffer());
        Muls(mTemp, mLocal, beta1, length);
        LocalTensor<T> gradTemp = mTemp + length;
        Muls(gradTemp, gradLocal, oneMinusBeta1, length);
        Adds(mOutLocal, mTemp, gradTemp, length);

        // v_new = beta2 * v + (1 - beta2) * grad^2
        T oneMinusBeta2 = 1 - beta2;
        LocalTensor<T> vTemp = vTemp = reinterpret_cast<T*>(pipe->GetL1Buffer()) + 2 * length;
        Muls(vTemp, vLocal, beta2, length);
        Square(gradTemp, gradLocal, length);
        Muls(gradTemp, gradTemp, oneMinusBeta2, length);
        Adds(vOutLocal, vTemp, gradTemp, length);

        // Bias correction
        // m_hat = m / (1 - beta1^t)
        T oneMinusBeta1Power = 1 - beta1_power;
        LocalTensor<T> mHat = mHat = reinterpret_cast<T*>(pipe->GetL1Buffer()) + 3 * length;
        Divs(mHat, mOutLocal, oneMinusBeta1Power, length);

        // v_hat = v / (1 - beta2^t)
        T oneMinusBeta2Power = 1 - beta2_power;
        LocalTensor<T> vHat = vHat = reinterpret_cast<T*>(pipe->GetL1Buffer()) + 4 * length;
        Divs(vHat, vOutLocal, oneMinusBeta2Power, length);

        // update = lr * m_hat / (sqrt(v_hat) + eps)
        LocalTensor<T> update = reinterpret_cast<T*>(pipe->GetL1Buffer()) + 5 * length;
        Sqrt(gradTemp, vHat, length);
        Adds(gradTemp, gradTemp, eps, length);
        Divs(gradTemp, mHat, gradTemp, length);
        Muls(update, gradTemp, lr, length);

        // var_decay = lr * weight_decay * var (decoupled weight decay)
        LocalTensor<T> varDecay = reinterpret_cast<T*>(pipe->GetL1Buffer()) + 6 * length;
        T lrTimesWeightDecay = lr * weight_decay;
        Muls(varDecay, varLocal, lrTimesWeightDecay, length);

        // var_new = var - update - lr * weight_decay * var
        Subs(varOutLocal, varLocal, update, length);
        Subs(varOutLocal, varOutLocal, varDecay, length);
    }
};

// FP16 specialization with FP32 intermediate computation
template <>
struct MyApplyAdamWOp<half> {
    __aicore__ inline void Process(
        LocalTensor<half>& varLocal, LocalTensor<half>& mLocal, LocalTensor<half>& vLocal,
        LocalTensor<half>& gradLocal, LocalTensor<half>& varOutLocal,
        LocalTensor<half>& mOutLocal, LocalTensor<half>& vOutLocal,
        float lr, float beta1, float beta2, float eps, float weight_decay,
        float beta1_power, float beta2_power,
        uint32_t length)
    {
        // Cast FP16 to FP32 for computation
        LocalTensor<float> varFp32 = reinterpret_cast<float*>(pipe->GetL1Buffer());
        LocalTensor<float> mFp32 = varFp32 + length;
        LocalTensor<float> vFp32 = mFp32 + length;
        LocalTensor<float> gradFp32 = vFp32 + length;
        LocalTensor<float> varOutFp32 = gradFp32 + length;
        LocalTensor<float> mOutFp32 = varOutFp32 + length;
        LocalTensor<float> vOutFp32 = mOutFp32 + length;

        Cast(varFp32, varLocal, RoundMode::CAST_NONE, length);
        Cast(mFp32, mLocal, RoundMode::CAST_NONE, length);
        Cast(vFp32, vLocal, RoundMode::CAST_NONE, length);
        Cast(gradFp32, gradLocal, RoundMode::CAST_NONE, length);

        // Compute in FP32
        float oneMinusBeta1 = 1.0f - beta1;
        LocalTensor<float> mTemp = reinterpret_cast<float*>(pipe->GetL1Buffer()) + 7 * length;
        LocalTensor<float> gradTemp = mTemp + length;
        Muls(mTemp, mFp32, beta1, length);
        Muls(gradTemp, gradFp32, oneMinusBeta1, length);
        Adds(mOutFp32, mTemp, gradTemp, length);

        float oneMinusBeta2 = 1.0f - beta2;
        LocalTensor<float> vTemp = vTemp = reinterpret_cast<float*>(pipe->GetL1Buffer()) + 9 * length;
        Muls(vTemp, vFp32, beta2, length);
        Square(gradTemp, gradFp32, length);
        Muls(gradTemp, gradTemp, oneMinusBeta2, length);
        Adds(vOutFp32, vTemp, gradTemp, length);

        float oneMinusBeta1Power = 1.0f - beta1_power;
        LocalTensor<float> mHat = reinterpret_cast<float*>(pipe->GetL1Buffer()) + 11 * length;
        Divs(mHat, mOutFp32, oneMinusBeta1Power, length);

        float oneMinusBeta2Power = 1.0f - beta2_power;
        LocalTensor<float> vHat = reinterpret_cast<float*>(pipe->GetL1Buffer()) + 12 * length;
        Divs(vHat, vOutFp32, oneMinusBeta2Power, length);

        LocalTensor<float> update = reinterpret_cast<float*>(pipe->GetL1Buffer()) + 13 * length;
        Sqrt(gradTemp, vHat, length);
        Adds(gradTemp, gradTemp, eps, length);
        Divs(gradTemp, mHat, gradTemp, length);
        Muls(update, gradTemp, lr, length);

        LocalTensor<float> varDecay = reinterpret_cast<float*>(pipe->GetL1Buffer()) + 14 * length;
        float lrTimesWeightDecay = lr * weight_decay;
        Muls(varDecay, varFp32, lrTimesWeightDecay, length);

        Subs(varOutFp32, varFp32, update, length);
        Subs(varOutFp32, varOutFp32, varDecay, length);

        // Cast FP32 back to FP16
        Cast(varOutLocal, varOutFp32, RoundMode::CAST_ROUND, length);
        Cast(mOutLocal, mOutFp32, RoundMode::CAST_ROUND, length);
        Cast(vOutLocal, vOutFp32, RoundMode::CAST_ROUND, length);
    }
};

} // namespace MyApplyAdamWDag

#endif // MY_APPLY_ADAM_W_DAG_H
