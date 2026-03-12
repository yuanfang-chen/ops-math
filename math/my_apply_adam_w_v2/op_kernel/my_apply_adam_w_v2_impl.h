/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w_v2_impl.h
 * \brief Implementation of MyApplyAdamWV2Op class for my_apply_adam_w_v2 operator
 * 
 * This operator implements the AdamW optimization algorithm:
 * 
 * Mathematical formula (PyTorch reference: torch.optim.AdamW):
 * 1. Gradient preprocessing (optional):
 *    g_t = -g_t if maximize else g_t
 * 
 * 2. Decoupled weight decay (AdamW key feature):
 *    θ_t = θ_t * (1 - lr * weight_decay)
 * 
 * 3. Momentum update:
 *    m_t = β₁ * m_{t-1} + (1 - β₁) * g_t
 *    v_t = β₂ * v_{t-1} + (1 - β₂) * g_t²
 * 
 * 4. AMSGrad (optional):
 *    v_t = max(v_t, max_grad_norm)
 *    max_grad_norm = v_t
 * 
 * 5. Bias correction:
 *    m̂_t = m_t / (1 - β₁^t)
 *    v̂_t = v_t / (1 - β₂^t)
 * 
 * 6. Parameter update:
 *    θ_{t+1} = θ_t - lr / (√v̂_t + ε) * m̂_t
 */

#include "kernel_operator.h"

namespace optiling {
struct MyApplyAdamWV2TilingData {
    int64_t totalNum;
    int64_t usedCoreNum;
    int64_t blockFactor;
    int64_t ubFactor;
    float lr;
    float beta1;
    float beta2;
    float epsilon;
    float weightDecay;
    int64_t amsgrad;
    int64_t maximize;
    int64_t step;
    int64_t tilingKey;
};
}

using namespace AscendC;

namespace MyApplyAdamWV2 {

// Buffer configuration
constexpr int32_t BUFFER_NUM = 1;  // Phase 1: single buffer
constexpr int32_t IN_BUFFER_NUM = 4;   // var, m, v, grad
constexpr int32_t OUT_BUFFER_NUM = 3;  // var, m, v (output)

template <typename T>
class MyApplyAdamWV2Op {
public:
    __aicore__ inline MyApplyAdamWV2Op() {}
    
    __aicore__ inline void Init(
        GM_ADDR var, GM_ADDR m, GM_ADDR v, 
        GM_ADDR grad, GM_ADDR step, GM_ADDR max_grad_norm,
        GM_ADDR workspace,
        const MyApplyAdamWV2TilingData* tilingData);
    
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const MyApplyAdamWV2TilingData* tilingData);
    __aicore__ inline void CopyIn(int64_t progress, int64_t calcCount);
    __aicore__ inline void Compute(int64_t calcCount);
    __aicore__ inline void CopyOut(int64_t progress, int64_t calcCount);

private:
    // Pipe for buffer management
    TPipe pipe_;
    
    // Input queues (Phase 1: single buffer)
    TQue<QuePosition::VECIN, BUFFER_NUM> queVarIn_;
    TQue<QuePosition::VECIN, BUFFER_NUM> queMIn_;
    TQue<QuePosition::VECIN, BUFFER_NUM> queVIn_;
    TQue<QuePosition::VECIN, BUFFER_NUM> queGradIn_;
    
    // Output queues (Phase 1: single buffer)
    TQue<QuePosition::VECOUT, BUFFER_NUM> queVarOut_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queMOut_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queVOut_;
    
    // Temporary calculation buffers
    TBuf<QuePosition::VECCALC> tempBufGradSq_;    // grad²
    TBuf<QuePosition::VECCALC> tempBufMHat_;      // m̂ (bias-corrected m)
    TBuf<QuePosition::VECCALC> tempBufVHat_;      // v̂ (bias-corrected v)
    TBuf<QuePosition::VECCALC> tempBufSqrtV_;     // √v̂
    TBuf<QuePosition::VECCALC> tempBufDenom_;     // √v̂ + ε
    TBuf<QuePosition::VECCALC> tempBufUpdate_;    // lr/(√v̂+ε)·m̂
    
    // Global memory tensors
    GlobalTensor<T> gmVar_;
    GlobalTensor<T> gmM_;
    GlobalTensor<T> gmV_;
    GlobalTensor<T> gmGrad_;
    GlobalTensor<T> gmMaxGradNorm_;
    
    // Tiling parameters
    int64_t totalNum_ = 0;
    int64_t blockLength_ = 0;    // Elements for this core
    int64_t ubFactor_ = 0;       // Elements per UB iteration
    
    // Scalar parameters (casted to T for computation)
    int64_t step_ = 0;
    float lr_ = 0;
    float beta1_ = 0;
    float beta2_ = 0;
    float epsilon_ = 0;
    float weightDecay_ = 0;
    bool amsgrad_ = false;
    bool maximize_ = false;
    
    // Pre-computed coefficients
    T oneSubBeta1_ = 0;
    T oneSubBeta2_ = 0;
    T realBeta1_ = 0;
    T realBeta2_ = 0;
    T realEps_ = 0;
    T realLr_ = 0;
    T realWeightDecay_ = 0;
};

template <typename T>
__aicore__ inline void MyApplyAdamWV2Op<T>::ParseTilingData(
    const MyApplyAdamWV2TilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    ubFactor_ = tilingData->ubFactor;
    
    step_ = tilingData->step;
    lr_ = tilingData->lr;
    beta1_ = tilingData->beta1;
    beta2_ = tilingData->beta2;
    epsilon_ = tilingData->epsilon;
    weightDecay_ = tilingData->weightDecay;
    
    amsgrad_ = (tilingData->amsgrad != 0);
    maximize_ = (tilingData->maximize != 0);
    
    // Pre-compute coefficients
    oneSubBeta1_ = static_cast<T>(1.0f - beta1_);
    oneSubBeta2_ = static_cast<T>(1.0f - beta2_);
    realBeta1_ = static_cast<T>(beta1_);
    realBeta2_ = static_cast<T>(beta2_);
    realEps_ = static_cast<T>(epsilon_);
    realLr_ = static_cast<T>(lr_);
    realWeightDecay_ = static_cast<T>(weightDecay_);
}

template <typename T>
__aicore__ inline void MyApplyAdamWV2Op<T>::Init(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, 
    GM_ADDR grad, GM_ADDR step, GM_ADDR max_grad_norm,
    GM_ADDR workspace,
    const MyApplyAdamWV2TilingData* tilingData)
{
    // Parse tiling data
    ParseTilingData(tilingData);
    
    // Calculate data range for this core
    int64_t blockIdx = GetBlockIdx();
    int64_t usedCoreNum = tilingData->usedCoreNum;
    int64_t blockFactor = tilingData->blockFactor;
    
    int64_t startIdx = blockIdx * blockFactor;
    int64_t endIdx = startIdx + blockFactor;
    if (endIdx > totalNum_) {
        endIdx = totalNum_;
    }
    blockLength_ = endIdx - startIdx;
    
    // If this core has no data to process, return
    if (blockLength_ <= 0) {
        return;
    }
    
    // Set global memory buffers with offset
    gmVar_.SetGlobalBuffer((__gm__ T*)var + startIdx, blockLength_);
    gmM_.SetGlobalBuffer((__gm__ T*)m + startIdx, blockLength_);
    gmV_.SetGlobalBuffer((__gm__ T*)v + startIdx, blockLength_);
    gmGrad_.SetGlobalBuffer((__gm__ T*)grad + startIdx, blockLength_);
    
    if (amsgrad_) {
        gmMaxGradNorm_.SetGlobalBuffer((__gm__ T*)max_grad_norm + startIdx, blockLength_);
    }
    
    // Initialize input queues
    pipe_.InitBuffer(queVarIn_, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(queMIn_, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(queVIn_, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(queGradIn_, BUFFER_NUM, ubFactor_ * sizeof(T));
    
    // Initialize output queues
    pipe_.InitBuffer(queVarOut_, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(queMOut_, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(queVOut_, BUFFER_NUM, ubFactor_ * sizeof(T));
    
    // Initialize temporary calculation buffers
    pipe_.InitBuffer(tempBufGradSq_, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(tempBufMHat_, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(tempBufVHat_, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(tempBufSqrtV_, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(tempBufDenom_, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(tempBufUpdate_, ubFactor_ * sizeof(T));
}

template <typename T>
__aicore__ inline void MyApplyAdamWV2Op<T>::Process()
{
    // If this core has no data, return
    if (blockLength_ <= 0) {
        return;
    }
    
    // Calculate number of UB iterations
    int64_t loopCount = (blockLength_ + ubFactor_ - 1) / ubFactor_;
    
    // Process each UB iteration
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t calcCount = ubFactor_;
        if (i == loopCount - 1) {
            // Last iteration: handle remaining elements
            calcCount = blockLength_ - ubFactor_ * i;
        }
        
        CopyIn(i, calcCount);
        Compute(calcCount);
        CopyOut(i, calcCount);
    }
}

template <typename T>
__aicore__ inline void MyApplyAdamWV2Op<T>::CopyIn(int64_t progress, int64_t calcCount)
{
    // Defensive check: ensure calcCount is valid
    if (calcCount <= 0) {
        return;
    }
    
    // Allocate local tensors
    LocalTensor<T> varLocal = queVarIn_.AllocTensor<T>();
    LocalTensor<T> mLocal = queMIn_.AllocTensor<T>();
    LocalTensor<T> vLocal = queVIn_.AllocTensor<T>();
    LocalTensor<T> gradLocal = queGradIn_.AllocTensor<T>();
    
    // Copy data from GM to UB
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = calcCount * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    
    DataCopyPad(varLocal, gmVar_[progress * ubFactor_], copyParams, {false, 0, 0, 0});
    DataCopyPad(mLocal, gmM_[progress * ubFactor_], copyParams, {false, 0, 0, 0});
    DataCopyPad(vLocal, gmV_[progress * ubFactor_], copyParams, {false, 0, 0, 0});
    DataCopyPad(gradLocal, gmGrad_[progress * ubFactor_], copyParams, {false, 0, 0, 0});
    
    // Enqueue input tensors
    queVarIn_.EnQue(varLocal);
    queMIn_.EnQue(mLocal);
    queVIn_.EnQue(vLocal);
    queGradIn_.EnQue(gradLocal);
}

template <typename T>
__aicore__ inline void MyApplyAdamWV2Op<T>::Compute(int64_t calcCount)
{
    // Dequeue input tensors
    LocalTensor<T> varLocal = queVarIn_.DeQue<T>();
    LocalTensor<T> mLocal = queMIn_.DeQue<T>();
    LocalTensor<T> vLocal = queVIn_.DeQue<T>();
    LocalTensor<T> gradLocal = queGradIn_.DeQue<T>();
    
    // Allocate output tensors
    LocalTensor<T> varOut = queVarOut_.AllocTensor<T>();
    LocalTensor<T> mOut = queMOut_.AllocTensor<T>();
    LocalTensor<T> vOut = queVOut_.AllocTensor<T>();
    
    // Get temporary calculation buffers
    LocalTensor<T> gradSq = tempBufGradSq_.Get<T>();
    LocalTensor<T> mHat = tempBufMHat_.Get<T>();
    LocalTensor<T> vHat = tempBufVHat_.Get<T>();
    LocalTensor<T> sqrtV = tempBufSqrtV_.Get<T>();
    LocalTensor<T> denom = tempBufDenom_.Get<T>();
    LocalTensor<T> update = tempBufUpdate_.Get<T>();
    
    // Step 1: Gradient preprocessing (maximize mode)
    if (maximize_) {
        Muls(gradLocal, gradLocal, static_cast<T>(-1.0f), calcCount);
    }
    
    // Step 2: Decoupled weight decay (AdamW key feature)
    // var_out = var * (1 - lr * weight_decay)
    // We'll apply this at the end: var_out = var - update - lr * weight_decay * var
    
    // Step 3: Momentum update
    // m_out = beta1 * m + (1 - beta1) * grad
    Muls(mOut, mLocal, realBeta1_, calcCount);               // mOut = beta1 * m
    Muls(gradSq, gradLocal, oneSubBeta1_, calcCount);         // gradSq = (1-beta1) * grad (reuse buffer)
    Add(mOut, mOut, gradSq, calcCount);                      // mOut = beta1*m + (1-beta1)*grad
    
    // v_out = beta2 * v + (1 - beta2) * grad^2
    Mul(gradSq, gradLocal, gradLocal, calcCount);            // gradSq = grad^2
    Muls(vOut, vLocal, realBeta2_, calcCount);                // vOut = beta2 * v
    Muls(gradSq, gradSq, oneSubBeta2_, calcCount);            // gradSq = (1-beta2) * grad^2
    Add(vOut, vOut, gradSq, calcCount);                      // vOut = beta2*v + (1-beta2)*grad^2
    
    // Step 4: AMSGrad (Phase 1: basic framework)
    // if (amsgrad_) {
    //     // vOut = max(vOut, max_grad_norm)
    // }
    
    // Step 5: Apply bias correction and compute update
    // Following official ApplyAdamWV2 implementation:
    // - stepSize = lr / biasCorrection1
    // - biasCorrection2Sqrt = 1 / sqrt(biasCorrection2)
    // - denom = sqrt(v_out) * biasCorrection2Sqrt + eps
    // - update = stepSize * m / denom
    
    // IMPORTANT: step_t = step + 1 (PyTorch does step_t += 1 before computing bias correction)
    int64_t step_t = step_ + 1;
    T beta1PowStep = static_cast<T>(1.0f);
    T beta2PowStep = static_cast<T>(1.0f);
    for (int64_t i = 0; i < step_t; i++) {
        beta1PowStep = beta1PowStep * static_cast<T>(beta1_);
        beta2PowStep = beta2PowStep * static_cast<T>(beta2_);
    }
    T biasCorrection1 = static_cast<T>(1.0f) - beta1PowStep;
    T biasCorrection2 = static_cast<T>(1.0f) - beta2PowStep;
    
    // Pre-compute stepSize and biasCorrection2Sqrt (same as official implementation)
    T stepSize = realLr_ / biasCorrection1;
    T biasCorrection2Sqrt = static_cast<T>(1.0f) / sqrt(biasCorrection2);
    
    // Compute denom = sqrt(v_out) * biasCorrection2Sqrt + eps
    // Use sqrtV buffer to store sqrt(v_out) - don't overwrite vOut!
    Sqrt(sqrtV, vOut, calcCount);
    // denom = sqrtV * biasCorrection2Sqrt
    Muls(denom, sqrtV, biasCorrection2Sqrt, calcCount);
    // denom = denom + eps
    Adds(denom, denom, realEps_, calcCount);
    
    // Compute m / denom using reciprocal (no Div in Ascend C)
    // mDivDenom = 1 / denom
    LocalTensor<T> mDivDenom = vHat;  // Reuse vHat buffer (vOut not needed anymore)
    Reciprocal(mDivDenom, denom, calcCount);
    
    // mDivDenom = m * (1/denom) = m / denom
    Mul(mDivDenom, mOut, mDivDenom, calcCount);
    
    // Compute update = stepSize * (m / denom)
    Muls(update, mDivDenom, stepSize, calcCount);
    
    // Apply decoupled weight decay BEFORE updating parameters
    // PyTorch: param.mul_(1 - lr * weight_decay).sub_(update)
    T weightDecayFactor = static_cast<T>(1.0f - lr_ * weightDecay_);
    Muls(varOut, varLocal, weightDecayFactor, calcCount);
    
    // Subtract update: varOut = varOut - update
    Sub(varOut, varOut, update, calcCount);
    
    // Enqueue output tensors
    queVarOut_.EnQue<T>(varOut);
    queMOut_.EnQue<T>(mOut);
    queVOut_.EnQue<T>(vOut);
    
    // Release input tensors
    queVarIn_.FreeTensor(varLocal);
    queMIn_.FreeTensor(mLocal);
    queVIn_.FreeTensor(vLocal);
    queGradIn_.FreeTensor(gradLocal);
}

template <typename T>
__aicore__ inline void MyApplyAdamWV2Op<T>::CopyOut(int64_t progress, int64_t calcCount)
{
    // Dequeue output tensors
    LocalTensor<T> varOut = queVarOut_.DeQue<T>();
    LocalTensor<T> mOut = queMOut_.DeQue<T>();
    LocalTensor<T> vOut = queVOut_.DeQue<T>();
    
    // Copy data from UB to GM
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = calcCount * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    
    DataCopyPad(gmVar_[progress * ubFactor_], varOut, copyParams);
    DataCopyPad(gmM_[progress * ubFactor_], mOut, copyParams);
    DataCopyPad(gmV_[progress * ubFactor_], vOut, copyParams);
    
    // Release output tensors
    queVarOut_.FreeTensor(varOut);
    queMOut_.FreeTensor(mOut);
    queVOut_.FreeTensor(vOut);
}

}  // namespace MyApplyAdamWV2
