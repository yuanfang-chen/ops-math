/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file my_apply_adam_w.h
 * @brief Kernel implementation for my_apply_adam_w operator
 */

#ifndef OP_KERNEL_MY_APPLY_ADAM_W_H_
#define OP_KERNEL_MY_APPLY_ADAM_W_H_

#include "ascendc/ascend_c.h"
#include "my_apply_adam_w_tiling_key.h"
#include "my_apply_adam_w_tiling_data.h"

using namespace ascendc;

constexpr uint32_t BUFFER_NUM = 2;

template<typename T>
class KernelMyApplyAdamW {
public:
    __aicore__ inline KernelMyApplyAdamW() {}
    __aicore__ inline void Init(
        GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
        GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
        GM_ADDR eps, GM_ADDR weight_decay,
        GM_ADDR beta1_power, GM_ADDR beta2_power,
        const MyApplyAdamWTilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t loopIndex);
    __aicore__ inline void Compute(int32_t loopIndex);
    __aicore__ inline void CopyOut(int32_t loopIndex);

private:
    // Tiling data
    int64_t totalLength;
    int64_t tileNum;
    int64_t tileLength;

    // Scalar parameters
    T lr;
    T beta1;
    T beta2;
    T eps;
    T weight_decay;
    T beta1_power;
    T beta2_power;

    // Buffers
    TQue<2, T> queueVar;
    TQue<2, T> queueM;
    TQue<2, T> queueV;
    TQue<2, T> queueGrad;
    TQue<2, T> queueVarOut;
    TQue<2, T> queueMOut;
    TQue<2, T> queueVOut;

    // GM addresses
    GM_ADDR gmVar;
    GM_ADDR gmM;
    GM_ADDR gmV;
    GM_ADDR gmGrad;
    GM_ADDR gmLr;
    GM_ADDR gmBeta1;
    GM_ADDR gmBeta2;
    GM_ADDR gmEps;
    GM_ADDR gmWeightDecay;
    GM_ADDR gmBeta1Power;
    GM_ADDR gmBeta2Power;
};

// Specialization for half type (FP16) with FP32 intermediate computation
template<>
class KernelMyApplyAdamW<half> {
public:
    __aicore__ inline KernelMyApplyAdamW() {}
    __aicore__ inline void Init(
        GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
        GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
        GM_ADDR eps, GM_ADDR weight_decay,
        GM_ADDR beta1_power, GM_ADDR beta2_power,
        const MyApplyAdamWTilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t loopIndex);
    __aicore__ inline void Compute(int32_t loopIndex);
    __aicore__ inline void CopyOut(int32_t loopIndex);

private:
    // Tiling data
    int64_t totalLength;
    int64_t tileNum;
    int64_t tileLength;

    // Scalar parameters (stored as float for intermediate computation)
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    float beta1_power;
    float beta2_power;

    // Buffers for FP16 input
    TQue<2, half> queueVar;
    TQue<2, half> queueM;
    TQue<2, half> queueV;
    TQue<2, half> queueGrad;
    TQue<2, half> queueVarOut;
    TQue<2, half> queueMOut;
    TQue<2, half> queueVOut;

    // Buffers for FP32 intermediate computation
    TQue<2, float> queueVarFp32;
    TQue<2, float> queueMFp32;
    TQue<2, float> queueVFp32;
    TQue<2, float> queueGradFp32;
    TQue<2, float> queueVarOutFp32;
    TQue<2, float> queueMOutFp32;
    TQue<2, float> queueVOutFp32;

    // GM addresses
    GM_ADDR gmVar;
    GM_ADDR gmM;
    GM_ADDR gmV;
    GM_ADDR gmGrad;
    GM_ADDR gmLr;
    GM_ADDR gmBeta1;
    GM_ADDR gmBeta2;
    GM_ADDR gmEps;
    GM_ADDR gmWeightDecay;
    GM_ADDR gmBeta1Power;
    GM_ADDR gmBeta2Power;
};

// Inline implementations for float type
template<typename T>
__aicore__ inline void KernelMyApplyAdamW<T>::Init(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
    GM_ADDR eps, GM_ADDR weight_decay,
    GM_ADDR beta1_power, GM_ADDR beta2_power,
    const MyApplyAdamWTilingData* tilingData)
{
    totalLength = tilingData->totalLength;
    tileNum = tilingData->tileNum;
    tileLength = totalLength / tileNum;

    // Get scalar values from scalar tensors
    auto scalarLr = reinterpret_cast<T*>(lr);
    auto scalarBeta1 = reinterpret_cast<T*>(beta1);
    auto scalarBeta2 = reinterpret_cast<T*>(beta2);
    auto scalarEps = reinterpret_cast<T*>(eps);
    auto scalarWeightDecay = reinterpret_cast<T*>(weight_decay);
    auto scalarBeta1Power = reinterpret_cast<T*>(beta1_power);
    auto scalarBeta2Power = reinterpret_cast<T*>(beta2_power);

    lr = *scalarLr;
    beta1 = *scalarBeta1;
    beta2 = *scalarBeta2;
    eps = *scalarEps;
    weight_decay = *scalarWeightDecay;
    beta1_power = *scalarBeta1Power;
    beta2_power = *scalarBeta2Power;

    // Store GM addresses
    gmVar = var;
    gmM = m;
    gmV = v;
    gmGrad = grad;
    gmLr = lr;
    gmBeta1 = beta1;
    gmBeta2 = beta2;
    gmEps = eps;
    gmWeightDecay = weight_decay;
    gmBeta1Power = beta1_power;
    gmBeta2Power = beta2_power;

    // Initialize buffers with double buffering
    pipe.InitBuffer(queueVar, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueM, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueV, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueGrad, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueVarOut, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueMOut, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueVOut, BUFFER_NUM, tileLength * sizeof(T));
}

template<typename T>
__aicore__ inline void KernelMyApplyAdamW<T>::Process()
{
    int32_t loopCount = tileNum;
    for (int32_t i = 0; i < loopCount; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

template<typename T>
__aicore__ inline void KernelMyApplyAdamW<T>::CopyIn(int32_t loopIndex)
{
    // Calculate offset for this tile
    uint64_t offset = loopIndex * tileLength;
    uint64_t copyLength = tileLength;

    // Handle last tile (may have remainder)
    if (loopIndex == tileNum - 1) {
        copyLength = totalLength - offset;
    }

    // Get buffer index for double buffering
    auto bufIdx = loopIndex % BUFFER_NUM;

    // Copy data from GM to UB
    DataCopy(queueVar.at(bufIdx), reinterpret_cast<T*>(gmVar) + offset, copyLength);
    DataCopy(queueM.at(bufIdx), reinterpret_cast<T*>(gmM) + offset, copyLength);
    DataCopy(queueV.at(bufIdx), reinterpret_cast<T*>(gmV) + offset, copyLength);
    DataCopy(queueGrad.at(bufIdx), reinterpret_cast<T*>(gmGrad) + offset, copyLength);
}

template<typename T>
__aicore__ inline void KernelMyApplyAdamW<T>::Compute(int32_t loopIndex)
{
    auto bufIdx = loopIndex % BUFFER_NUM;
    auto tileLengthVar = (loopIndex == tileNum - 1) ? (totalLength - loopIndex * tileLength) : tileLength;

    // Get local tensors
    LocalTensor<T> varLocal = queueVar.at(bufIdx);
    LocalTensor<T> mLocal = queueM.at(bufIdx);
    LocalTensor<T> vLocal = queueV.at(bufIdx);
    LocalTensor<T> gradLocal = queueGrad.at(bufIdx);
    LocalTensor<T> varOutLocal = queueVarOut.at(bufIdx);
    LocalTensor<T> mOutLocal = queueMOut.at(bufIdx);
    LocalTensor<T> vOutLocal = queueVOut.at(bufIdx);

    // Allocate temporary buffers on stack
    LocalTensor<T> mTemp = reinterpret_cast<T*>(pipe.GetL1Buffer());
    LocalTensor<T> vTemp = reinterpret_cast<T*>(pipe.GetL1Buffer()) + tileLengthVar;
    LocalTensor<T> gradTemp = reinterpret_cast<T*>(pipe.GetL1Buffer()) + 2 * tileLengthVar;
    LocalTensor<T> mHat = reinterpret_cast<T*>(pipe.GetL1Buffer()) + 3 * tileLengthVar;
    LocalTensor<T> vHat = reinterpret_cast<T*>(pipe.GetL1Buffer()) + 4 * tileLengthVar;
    LocalTensor<T> update = reinterpret_cast<T*>(pipe.GetL1Buffer()) + 5 * tileLengthVar;
    LocalTensor<T> varDecay = reinterpret_cast<T*>(pipe.GetL1Buffer()) + 6 * tileLengthVar;

    // Step 1: Update first moment m_t = β1 * m_{t-1} + (1 - β1) * g_t
    // mTemp = β1 * m
    Muls(mTemp, mLocal, beta1, tileLengthVar);
    // gradTemp = (1 - β1) * grad
    T oneMinusBeta1 = 1 - beta1;
    Muls(gradTemp, gradLocal, oneMinusBeta1, tileLengthVar);
    // m_new = mTemp + gradTemp
    Adds(mOutLocal, mTemp, gradTemp, tileLengthVar);

    // Step 2: Update second moment v_t = β2 * v_{t-1} + (1 - β2) * g_t^2
    // vTemp = β2 * v
    Muls(vTemp, vLocal, beta2, tileLengthVar);
    // gradTemp = (1 - β2) * grad^2
    Square(gradTemp, gradLocal, tileLengthVar);
    T oneMinusBeta2 = 1 - beta2;
    Muls(gradTemp, gradTemp, oneMinusBeta2, tileLengthVar);
    // v_new = vTemp + gradTemp
    Adds(vOutLocal, vTemp, gradTemp, tileLengthVar);

    // Step 3: Bias correction
    // m̂_t = m_t / (1 - β1^t)
    T oneMinusBeta1Power = 1 - beta1_power;
    Divs(mHat, mOutLocal, oneMinusBeta1Power, tileLengthVar);
    // v̂_t = v_t / (1 - β2^t)
    T oneMinusBeta2Power = 1 - beta2_power;
    Divs(vHat, vOutLocal, oneMinusBeta2Power, tileLengthVar);

    // Step 4: Compute update = η / (√v̂ + ε) * m̂
    // gradTemp = √v̂
    Sqrt(gradTemp, vHat, tileLengthVar);
    // gradTemp = √v̂ + ε
    Adds(gradTemp, gradTemp, eps, tileLengthVar);
    // gradTemp = m̂ / (√v̂ + ε)
    Divs(gradTemp, mHat, gradTemp, tileLengthVar);
    // update = η * m̂ / (√v̂ + ε)
    Muls(update, gradTemp, lr, tileLengthVar);

    // Step 5: Apply weight decay (decoupled)
    // varDecay = η * λ * var
    Muls(varDecay, varLocal, lr * weight_decay, tileLengthVar);
    // var_new = var - update - η * λ * var
    Subs(varOutLocal, varLocal, update, tileLengthVar);
    Subs(varOutLocal, varOutLocal, varDecay, tileLengthVar);
}

template<typename T>
__aicore__ inline void KernelMyApplyAdamW<T>::CopyOut(int32_t loopIndex)
{
    uint64_t offset = loopIndex * tileLength;
    auto copyLength = tileLength;
    if (loopIndex == tileNum - 1) {
        copyLength = totalLength - offset;
    }

    auto bufIdx = loopIndex % BUFFER_NUM;

    // Copy results back to GM
    DataCopy(reinterpret_cast<T*>(gmVar) + offset, queueVarOut.at(bufIdx), copyLength);
    DataCopy(reinterpret_cast<T*>(gmM) + offset, queueMOut.at(bufIdx), copyLength);
    DataCopy(reinterpret_cast<T*>(gmV) + offset, queueVOut.at(bufIdx), copyLength);
}

// Inline implementations for half type (FP16) with FP32 intermediate computation
__aicore__ inline void KernelMyApplyAdamW<half>::Init(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
    GM_ADDR eps, GM_ADDR weight_decay,
    GM_ADDR beta1_power, GM_ADDR beta2_power,
    const MyApplyAdamWTilingData* tilingData)
{
    totalLength = tilingData->totalLength;
    tileNum = tilingData->tileNum;
    tileLength = totalLength / tileNum;

    // Get scalar values as float for intermediate computation
    auto scalarLr = reinterpret_cast<half*>(lr);
    auto scalarBeta1 = reinterpret_cast<half*>(beta1);
    auto scalarBeta2 = reinterpret_cast<half*>(beta2);
    auto scalarEps = reinterpret_cast<half*>(eps);
    auto scalarWeightDecay = reinterpret_cast<half*>(weight_decay);
    auto scalarBeta1Power = reinterpret_cast<half*>(beta1_power);
    auto scalarBeta2Power = reinterpret_cast<half*>(beta2_power);

    lr = static_cast<float>(*scalarLr);
    beta1 = static_cast<float>(*scalarBeta1);
    beta2 = static_cast<float>(*scalarBeta2);
    eps = static_cast<float>(*scalarEps);
    weight_decay = static_cast<float>(*scalarWeightDecay);
    beta1_power = static_cast<float>(*scalarBeta1Power);
    beta2_power = static_cast<float>(*scalarBeta2Power);

    // Store GM addresses
    gmVar = var;
    gmM = m;
    gmV = v;
    gmGrad = grad;
    gmLr = lr;
    gmBeta1 = beta1;
    gmBeta2 = beta2;
    gmEps = eps;
    gmWeightDecay = weight_decay;
    gmBeta1Power = beta1_power;
    gmBeta2Power = beta2_power;

    // Initialize FP16 buffers with double buffering
    pipe.InitBuffer(queueVar, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(queueM, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(queueV, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(queueGrad, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(queueVarOut, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(queueMOut, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(queueVOut, BUFFER_NUM, tileLength * sizeof(half));

    // Initialize FP32 buffers for intermediate computation
    pipe.InitBuffer(queueVarFp32, BUFFER_NUM, tileLength * sizeof(float));
    pipe.InitBuffer(queueMFp32, BUFFER_NUM, tileLength * sizeof(float));
    pipe.InitBuffer(queueVFp32, BUFFER_NUM, tileLength * sizeof(float));
    pipe.InitBuffer(queueGradFp32, BUFFER_NUM, tileLength * sizeof(float));
    pipe.InitBuffer(queueVarOutFp32, BUFFER_NUM, tileLength * sizeof(float));
    pipe.InitBuffer(queueMOutFp32, BUFFER_NUM, tileLength * sizeof(float));
    pipe.InitBuffer(queueVOutFp32, BUFFER_NUM, tileLength * sizeof(float));
}

__aicore__ inline void KernelMyApplyAdamW<half>::Process()
{
    int32_t loopCount = tileNum;
    for (int32_t i = 0; i < loopCount; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

__aicore__ inline void KernelMyApplyAdamW<half>::CopyIn(int32_t loopIndex)
{
    uint64_t offset = loopIndex * tileLength;
    uint64_t copyLength = tileLength;

    if (loopIndex == tileNum - 1) {
        copyLength = totalLength - offset;
    }

    auto bufIdx = loopIndex % BUFFER_NUM;

    // Copy FP16 data from GM to UB
    DataCopy(queueVar.at(bufIdx), reinterpret_cast<half*>(gmVar) + offset, copyLength);
    DataCopy(queueM.at(bufIdx), reinterpret_cast<half*>(gmM) + offset, copyLength);
    DataCopy(queueV.at(bufIdx), reinterpret_cast<half*>(gmV) + offset, copyLength);
    DataCopy(queueGrad.at(bufIdx), reinterpret_cast<half*>(gmGrad) + offset, copyLength);
}

__aicore__ inline void KernelMyApplyAdamW<half>::Compute(int32_t loopIndex)
{
    auto bufIdx = loopIndex % BUFFER_NUM;
    auto tileLengthVar = (loopIndex == tileNum - 1) ? (totalLength - loopIndex * tileLength) : tileLength;

    // Get FP16 local tensors
    LocalTensor<half> varLocal = queueVar.at(bufIdx);
    LocalTensor<half> mLocal = queueM.at(bufIdx);
    LocalTensor<half> vLocal = queueV.at(bufIdx);
    LocalTensor<half> gradLocal = queueGrad.at(bufIdx);

    // Get FP32 local tensors
    LocalTensor<float> varLocalFp32 = queueVarFp32.at(bufIdx);
    LocalTensor<float> mLocalFp32 = queueMFp32.at(bufIdx);
    LocalTensor<float> vLocalFp32 = queueVFp32.at(bufIdx);
    LocalTensor<float> gradLocalFp32 = queueGradFp32.at(bufIdx);

    // Cast FP16 to FP32
    Cast(varLocalFp32, varLocal, RoundMode::CAST_NONE, tileLengthVar);
    Cast(mLocalFp32, mLocal, RoundMode::CAST_NONE, tileLengthVar);
    Cast(vLocalFp32, vLocal, RoundMode::CAST_NONE, tileLengthVar);
    Cast(gradLocalFp32, gradLocal, RoundMode::CAST_NONE, tileLengthVar);

    // Get output FP32 tensors
    LocalTensor<float> varOutLocalFp32 = queueVarOutFp32.at(bufIdx);
    LocalTensor<float> mOutLocalFp32 = queueMOutFp32.at(bufIdx);
    LocalTensor<float> vOutLocalFp32 = queueVOutFp32.at(bufIdx);

    // Allocate temporary FP32 buffers
    LocalTensor<float> mTemp = reinterpret_cast<float*>(pipe.GetL1Buffer());
    LocalTensor<float> vTemp = mTemp + tileLengthVar;
    LocalTensor<float> gradTemp = vTemp + tileLengthVar;
    LocalTensor<float> mHat = gradTemp + tileLengthVar;
    LocalTensor<float> vHat = mHat + tileLengthVar;
    LocalTensor<float> update = vHat + tileLengthVar;
    LocalTensor<float> varDecay = update + tileLengthVar;

    // Step 1: Update first moment m_t = β1 * m_{t-1} + (1 - β1) * g_t
    Muls(mTemp, mLocalFp32, beta1, tileLengthVar);
    float oneMinusBeta1 = 1.0f - beta1;
    Muls(gradTemp, gradLocalFp32, oneMinusBeta1, tileLengthVar);
    Adds(mOutLocalFp32, mTemp, gradTemp, tileLengthVar);

    // Step 2: Update second moment v_t = β2 * v_{t-1} + (1 - β2) * g_t^2
    Muls(vTemp, vLocalFp32, beta2, tileLengthVar);
    Square(gradTemp, gradLocalFp32, tileLengthVar);
    float oneMinusBeta2 = 1.0f - beta2;
    Muls(gradTemp, gradTemp, oneMinusBeta2, tileLengthVar);
    Adds(vOutLocalFp32, vTemp, gradTemp, tileLengthVar);

    // Step 3: Bias correction
    float oneMinusBeta1Power = 1.0f - beta1_power;
    Divs(mHat, mOutLocalFp32, oneMinusBeta1Power, tileLengthVar);
    float oneMinusBeta2Power = 1.0f - beta2_power;
    Divs(vHat, vOutLocalFp32, oneMinusBeta2Power, tileLengthVar);

    // Step 4: Compute update = η / (√v̂ + ε) * m̂
    Sqrt(gradTemp, vHat, tileLengthVar);
    Adds(gradTemp, gradTemp, eps, tileLengthVar);
    Divs(gradTemp, mHat, gradTemp, tileLengthVar);
    Muls(update, gradTemp, lr, tileLengthVar);

    // Step 5: Apply weight decay (decoupled)
    float lrTimesWeightDecay = lr * weight_decay;
    Muls(varDecay, varLocalFp32, lrTimesWeightDecay, tileLengthVar);
    Subs(varOutLocalFp32, varLocalFp32, update, tileLengthVar);
    Subs(varOutLocalFp32, varOutLocalFp32, varDecay, tileLengthVar);
}

__aicore__ inline void KernelMyApplyAdamW<half>::CopyOut(int32_t loopIndex)
{
    uint64_t offset = loopIndex * tileLength;
    auto copyLength = tileLength;
    if (loopIndex == tileNum - 1) {
        copyLength = totalLength - offset;
    }

    auto bufIdx = loopIndex % BUFFER_NUM;

    // Get FP32 output tensors
    LocalTensor<float> varOutLocalFp32 = queueVarOutFp32.at(bufIdx);
    LocalTensor<float> mOutLocalFp32 = queueMOutFp32.at(bufIdx);
    LocalTensor<float> vOutLocalFp32 = queueVOutFp32.at(bufIdx);

    // Get FP16 output tensors
    LocalTensor<half> varOutLocal = queueVarOut.at(bufIdx);
    LocalTensor<half> mOutLocal = queueMOut.at(bufIdx);
    LocalTensor<half> vOutLocal = queueVOut.at(bufIdx);

    // Cast FP32 back to FP16
    Cast(varOutLocal, varOutLocalFp32, RoundMode::CAST_ROUND, copyLength);
    Cast(mOutLocal, mOutLocalFp32, RoundMode::CAST_ROUND, copyLength);
    Cast(vOutLocal, vOutLocalFp32, RoundMode::CAST_ROUND, copyLength);

    // Copy results back to GM
    DataCopy(reinterpret_cast<half*>(gmVar) + offset, varOutLocal, copyLength);
    DataCopy(reinterpret_cast<half*>(gmM) + offset, mOutLocal, copyLength);
    DataCopy(reinterpret_cast<half*>(gmV) + offset, vOutLocal, copyLength);
}

#endif // OP_KERNEL_MY_APPLY_ADAM_W_H_
