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
 * 
 * Fixed for CANN 9.0.0:
 * 1. Use Add for tensor + tensor operations
 * 2. Use Adds for tensor + scalar operations
 * 3. Correct scalar parameter reading
 * 4. Removed tiling key template mechanism
 * 5. Only FP32 support
 */

#ifndef OP_KERNEL_MY_APPLY_ADAM_W_H_
#define OP_KERNEL_MY_APPLY_ADAM_W_H_

#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;

// Kernel-side tiling data structure
namespace MyApplyAdamWNs {
struct MyApplyAdamWKernalTilingData {
    int64_t totalLength;
    int64_t tileNum;
    int64_t tileLength;
};
}  // namespace MyApplyAdamWNs

template<typename T>
class KernelMyApplyAdamW {
public:
    __aicore__ inline KernelMyApplyAdamW() {}
    __aicore__ inline void Init(
        GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
        GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
        GM_ADDR eps, GM_ADDR weight_decay,
        GM_ADDR beta1_power, GM_ADDR beta2_power,
        const MyApplyAdamWNs::MyApplyAdamWKernalTilingData& tilingData);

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

    // Pipe for double buffering
    TPipe pipe;

    // Input/Output queues
    TQue<QuePosition::VECIN, BUFFER_NUM> queueVar;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueM;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueV;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueGrad;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queueVarOut;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queueMOut;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queueVOut;

    // Separate TBuf for each temporary tensor
    TBuf<QuePosition::VECCALC> bufMTemp;
    TBuf<QuePosition::VECCALC> bufVTemp;
    TBuf<QuePosition::VECCALC> bufGradTemp;
    TBuf<QuePosition::VECCALC> bufMHat;
    TBuf<QuePosition::VECCALC> bufVHat;
    TBuf<QuePosition::VECCALC> bufUpdate;
    TBuf<QuePosition::VECCALC> bufVarDecay;

    // GM tensors for main data
    GlobalTensor<T> gmVar;
    GlobalTensor<T> gmM;
    GlobalTensor<T> gmV;
    GlobalTensor<T> gmGrad;
};

template<typename T>
__aicore__ inline void KernelMyApplyAdamW<T>::Init(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
    GM_ADDR eps, GM_ADDR weight_decay,
    GM_ADDR beta1_power, GM_ADDR beta2_power,
    const MyApplyAdamWNs::MyApplyAdamWKernalTilingData& tilingData)
{
    // Get tiling parameters
    totalLength = tilingData.totalLength;
    tileNum = tilingData.tileNum;
    tileLength = totalLength / tileNum;

    // Set global buffers for tensor data
    gmVar.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(var), totalLength);
    gmM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(m), totalLength);
    gmV.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(v), totalLength);
    gmGrad.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(grad), totalLength);

    // Read scalar values from GM_ADDR using GlobalTensor API
    // Each scalar is a 1-element tensor in GM
    GlobalTensor<T> lrGM;
    lrGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(lr), 1);
    this->lr = lrGM.GetValue(0);

    GlobalTensor<T> beta1GM;
    beta1GM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(beta1), 1);
    this->beta1 = beta1GM.GetValue(0);

    GlobalTensor<T> beta2GM;
    beta2GM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(beta2), 1);
    this->beta2 = beta2GM.GetValue(0);

    GlobalTensor<T> epsGM;
    epsGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(eps), 1);
    this->eps = epsGM.GetValue(0);

    GlobalTensor<T> weightDecayGM;
    weightDecayGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weight_decay), 1);
    this->weight_decay = weightDecayGM.GetValue(0);

    GlobalTensor<T> beta1PowerGM;
    beta1PowerGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(beta1_power), 1);
    this->beta1_power = beta1PowerGM.GetValue(0);

    GlobalTensor<T> beta2PowerGM;
    beta2PowerGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(beta2_power), 1);
    this->beta2_power = beta2PowerGM.GetValue(0);

    // Initialize input/output queues
    pipe.InitBuffer(queueVar, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueM, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueV, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueGrad, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueVarOut, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueMOut, BUFFER_NUM, tileLength * sizeof(T));
    pipe.InitBuffer(queueVOut, BUFFER_NUM, tileLength * sizeof(T));

    // Initialize separate TBuf for each temporary tensor
    pipe.InitBuffer(bufMTemp, tileLength * sizeof(T));
    pipe.InitBuffer(bufVTemp, tileLength * sizeof(T));
    pipe.InitBuffer(bufGradTemp, tileLength * sizeof(T));
    pipe.InitBuffer(bufMHat, tileLength * sizeof(T));
    pipe.InitBuffer(bufVHat, tileLength * sizeof(T));
    pipe.InitBuffer(bufUpdate, tileLength * sizeof(T));
    pipe.InitBuffer(bufVarDecay, tileLength * sizeof(T));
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
    uint64_t offset = loopIndex * tileLength;
    uint64_t copyLength = tileLength;

    if (loopIndex == tileNum - 1) {
        copyLength = totalLength - offset;
    }

    LocalTensor<T> varLocal = queueVar.AllocTensor<T>();
    LocalTensor<T> mLocal = queueM.AllocTensor<T>();
    LocalTensor<T> vLocal = queueV.AllocTensor<T>();
    LocalTensor<T> gradLocal = queueGrad.AllocTensor<T>();

    DataCopy(varLocal, gmVar[offset], copyLength);
    DataCopy(mLocal, gmM[offset], copyLength);
    DataCopy(vLocal, gmV[offset], copyLength);
    DataCopy(gradLocal, gmGrad[offset], copyLength);

    queueVar.EnQue(varLocal);
    queueM.EnQue(mLocal);
    queueV.EnQue(vLocal);
    queueGrad.EnQue(gradLocal);
}

template<typename T>
__aicore__ inline void KernelMyApplyAdamW<T>::Compute(int32_t loopIndex)
{
    auto tileLengthVar = (loopIndex == tileNum - 1) ? (totalLength - loopIndex * tileLength) : tileLength;

    LocalTensor<T> varLocal = queueVar.DeQue<T>();
    LocalTensor<T> mLocal = queueM.DeQue<T>();
    LocalTensor<T> vLocal = queueV.DeQue<T>();
    LocalTensor<T> gradLocal = queueGrad.DeQue<T>();

    LocalTensor<T> varOutLocal = queueVarOut.AllocTensor<T>();
    LocalTensor<T> mOutLocal = queueMOut.AllocTensor<T>();
    LocalTensor<T> vOutLocal = queueVOut.AllocTensor<T>();

    LocalTensor<T> mTemp = bufMTemp.Get<T>();
    LocalTensor<T> vTemp = bufVTemp.Get<T>();
    LocalTensor<T> gradTemp = bufGradTemp.Get<T>();
    LocalTensor<T> mHat = bufMHat.Get<T>();
    LocalTensor<T> vHat = bufVHat.Get<T>();
    LocalTensor<T> update = bufUpdate.Get<T>();
    LocalTensor<T> varDecay = bufVarDecay.Get<T>();

    // Step 1: m_t = β1 * m_{t-1} + (1 - β1) * g_t
    // mTemp = β1 * m
    Muls(mTemp, mLocal, beta1, tileLengthVar);
    // gradTemp = (1 - β1) * grad
    T oneMinusBeta1 = T(1) - beta1;
    Muls(gradTemp, gradLocal, oneMinusBeta1, tileLengthVar);
    // m_new = mTemp + gradTemp (tensor + tensor, use Add)
    Add(mOutLocal, mTemp, gradTemp, tileLengthVar);

    // Step 2: v_t = β2 * v_{t-1} + (1 - β2) * g_t^2
    // vTemp = β2 * v
    Muls(vTemp, vLocal, beta2, tileLengthVar);
    // gradTemp = grad^2 using Mul (dst = src1 * src2)
    Mul(gradTemp, gradLocal, gradLocal, tileLengthVar);
    T oneMinusBeta2 = T(1) - beta2;
    Muls(gradTemp, gradTemp, oneMinusBeta2, tileLengthVar);
    // v_new = vTemp + gradTemp (tensor + tensor, use Add)
    Add(vOutLocal, vTemp, gradTemp, tileLengthVar);

    // Step 3: Bias correction
    // m̂_t = m_t / (1 - β1^t)
    T oneMinusBeta1Power = T(1) - beta1_power;
    // Create scalar tensor for division: need to use Div (vector / vector)
    // Since Div requires vector/vector, we need a workaround
    // Use Muls to invert the scalar, then multiply
    T invBeta1 = T(1) / oneMinusBeta1Power;
    Muls(mHat, mOutLocal, invBeta1, tileLengthVar);
    // v̂_t = v_t / (1 - β2^t)
    T oneMinusBeta2Power = T(1) - beta2_power;
    T invBeta2 = T(1) / oneMinusBeta2Power;
    Muls(vHat, vOutLocal, invBeta2, tileLengthVar);

    // Step 4: update = η / (√v̂ + ε) * m̂
    // gradTemp = √v̂
    Sqrt(gradTemp, vHat, tileLengthVar);
    // gradTemp = √v̂ + ε (tensor + scalar, use Adds)
    Adds(gradTemp, gradTemp, eps, tileLengthVar);
    // gradTemp = m̂ / (√v̂ + ε) using Div (vector / vector)
    Div(gradTemp, mHat, gradTemp, tileLengthVar);
    // update = η * m̂ / (√v̂ + ε)
    Muls(update, gradTemp, lr, tileLengthVar);

    // Step 5: Apply weight decay (decoupled)
    // varDecay = η * λ * var
    Muls(varDecay, varLocal, lr * weight_decay, tileLengthVar);
    // var_new = var - update (tensor - tensor, use Sub)
    Sub(varOutLocal, varLocal, update, tileLengthVar);
    // var_new = var_new - varDecay (tensor - tensor, use Sub)
    Sub(varOutLocal, varOutLocal, varDecay, tileLengthVar);

    queueVar.FreeTensor(varLocal);
    queueM.FreeTensor(mLocal);
    queueV.FreeTensor(vLocal);
    queueGrad.FreeTensor(gradLocal);

    queueVarOut.EnQue(varOutLocal);
    queueMOut.EnQue(mOutLocal);
    queueVOut.EnQue(vOutLocal);
}

template<typename T>
__aicore__ inline void KernelMyApplyAdamW<T>::CopyOut(int32_t loopIndex)
{
    uint64_t offset = loopIndex * tileLength;
    auto copyLength = tileLength;
    if (loopIndex == tileNum - 1) {
        copyLength = totalLength - offset;
    }

    LocalTensor<T> varOutLocal = queueVarOut.DeQue<T>();
    LocalTensor<T> mOutLocal = queueMOut.DeQue<T>();
    LocalTensor<T> vOutLocal = queueVOut.DeQue<T>();

    DataCopy(gmVar[offset], varOutLocal, copyLength);
    DataCopy(gmM[offset], mOutLocal, copyLength);
    DataCopy(gmV[offset], vOutLocal, copyLength);

    queueVarOut.FreeTensor(varOutLocal);
    queueMOut.FreeTensor(mOutLocal);
    queueVOut.FreeTensor(vOutLocal);
}

#endif // OP_KERNEL_MY_APPLY_ADAM_W_H_
