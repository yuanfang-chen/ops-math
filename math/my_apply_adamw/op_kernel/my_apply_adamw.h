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
 * \file my_apply_adamw.h
 * \brief AdamW 优化器 Kernel 实现
 */
#ifndef MY_APPLY_ADAMW_H
#define MY_APPLY_ADAMW_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "my_apply_adamw_tiling_data.h"
#include "my_apply_adamw_tiling_key.h"

namespace NsMyApplyAdamw {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // Double Buffer

template <typename T>
class MyApplyAdamw {
public:
    __aicore__ inline MyApplyAdamw(){};

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR grad, GM_ADDR exp_avg, GM_ADDR exp_avg_sq,
                                GM_ADDR var_out, GM_ADDR exp_avg_out, GM_ADDR exp_avg_sq_out,
                                const MyApplyAdamwTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    
    // 输入队列 (Double Buffer)
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueVar;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGrad;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueExpAvg;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueExpAvgSq;
    
    // 输出队列 (Double Buffer)
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueVar;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueExpAvg;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueExpAvgSq;
    
    // 临时计算 buffer（FP32，用于混合精度）
    TBuf<TPosition::VECCALC> tmpBuf1;   // lr * wd * var (权重衰减)
    TBuf<TPosition::VECCALC> tmpBuf2;   // (1 - beta1) * grad
    TBuf<TPosition::VECCALC> tmpBuf3;   // grad^2
    TBuf<TPosition::VECCALC> tmpBuf4;   // (1 - beta2) * grad^2
    TBuf<TPosition::VECCALC> tmpBuf5;   // sqrt(v_hat) + eps
    TBuf<TPosition::VECCALC> tmpBuf6;   // m_hat / (sqrt(v_hat) + eps)
    TBuf<TPosition::VECCALC> tmpBuf7;   // stepSize * (m_hat / (sqrt(v_hat) + eps))
    TBuf<TPosition::VECCALC> tmpBuf8;   // intermediate
    TBuf<TPosition::VECCALC> tmpBuf9;   // intermediate
    TBuf<TPosition::VECCALC> tmpBuf10;  // intermediate
    
    // FP16/BF16 专用：FP32 计算 buffer
    TBuf<TPosition::VECCALC> fp32BufVar;
    TBuf<TPosition::VECCALC> fp32BufGrad;
    TBuf<TPosition::VECCALC> fp32BufExpAvg;
    TBuf<TPosition::VECCALC> fp32BufExpAvgSq;
    
    // GM 地址
    GlobalTensor<T> varGm;
    GlobalTensor<T> gradGm;
    GlobalTensor<T> expAvgGm;
    GlobalTensor<T> expAvgSqGm;
    GlobalTensor<T> varOutGm;
    GlobalTensor<T> expAvgOutGm;
    GlobalTensor<T> expAvgSqOutGm;
    
    // Tiling 参数
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    
    // 标量参数
    float lr_ = 0.0f;
    float beta1_ = 0.0f;
    float beta2_ = 0.0f;
    float eps_ = 0.0f;
    float wd_ = 0.0f;
    float stepSize_ = 0.0f;
    float invBiasCorrection1_ = 0.0f;
    float invBiasCorrection2_ = 0.0f;
};

template <typename T>
__aicore__ inline void MyApplyAdamw<T>::Init(
    GM_ADDR var, GM_ADDR grad, GM_ADDR exp_avg, GM_ADDR exp_avg_sq,
    GM_ADDR var_out, GM_ADDR exp_avg_out, GM_ADDR exp_avg_sq_out,
    const MyApplyAdamwTilingData* tilingData)
{
    // 计算当前核处理的元素数
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;
    
    // 获取标量参数
    lr_ = tilingData->lr;
    beta1_ = tilingData->beta1;
    beta2_ = tilingData->beta2;
    eps_ = tilingData->eps;
    wd_ = tilingData->wd;
    stepSize_ = tilingData->stepSize;
    invBiasCorrection1_ = tilingData->invBiasCorrection1;
    invBiasCorrection2_ = tilingData->invBiasCorrection2;
    
    // 初始化 GM 地址（偏移到当前核的数据）
    int64_t offset = tilingData->blockFactor * AscendC::GetBlockIdx();
    varGm.SetGlobalBuffer((__gm__ T*)var + offset, blockLength_);
    gradGm.SetGlobalBuffer((__gm__ T*)grad + offset, blockLength_);
    expAvgGm.SetGlobalBuffer((__gm__ T*)exp_avg + offset, blockLength_);
    expAvgSqGm.SetGlobalBuffer((__gm__ T*)exp_avg_sq + offset, blockLength_);
    varOutGm.SetGlobalBuffer((__gm__ T*)var_out + offset, blockLength_);
    expAvgOutGm.SetGlobalBuffer((__gm__ T*)exp_avg_out + offset, blockLength_);
    expAvgSqOutGm.SetGlobalBuffer((__gm__ T*)exp_avg_sq_out + offset, blockLength_);
    
    // 初始化输入队列（Double Buffer）
    pipe.InitBuffer(inQueueVar, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inQueueGrad, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inQueueExpAvg, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inQueueExpAvgSq, BUFFER_NUM, ubLength_ * sizeof(T));
    
    // 初始化输出队列（Double Buffer）
    pipe.InitBuffer(outQueueVar, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outQueueExpAvg, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outQueueExpAvgSq, BUFFER_NUM, ubLength_ * sizeof(T));
    
    // 初始化临时 buffer（FP32，用于混合精度计算）
    pipe.InitBuffer(tmpBuf1, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf2, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf3, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf4, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf5, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf6, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf7, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf8, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf9, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf10, ubLength_ * sizeof(float));
    
    // FP16/BF16 专用：FP32 buffer
    if constexpr (!std::is_same_v<T, float>) {
        pipe.InitBuffer(fp32BufVar, ubLength_ * sizeof(float));
        pipe.InitBuffer(fp32BufGrad, ubLength_ * sizeof(float));
        pipe.InitBuffer(fp32BufExpAvg, ubLength_ * sizeof(float));
        pipe.InitBuffer(fp32BufExpAvgSq, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void MyApplyAdamw<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // 分配输入 tensor
    LocalTensor<T> varLocal = inQueueVar.AllocTensor<T>();
    LocalTensor<T> gradLocal = inQueueGrad.AllocTensor<T>();
    LocalTensor<T> expAvgLocal = inQueueExpAvg.AllocTensor<T>();
    LocalTensor<T> expAvgSqLocal = inQueueExpAvgSq.AllocTensor<T>();
    
    // 从 GM 搬运到 UB
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    
    AscendC::DataCopyPad(varLocal, varGm[progress * ubLength_], copyParams, {false, 0, 0, 0});
    AscendC::DataCopyPad(gradLocal, gradGm[progress * ubLength_], copyParams, {false, 0, 0, 0});
    AscendC::DataCopyPad(expAvgLocal, expAvgGm[progress * ubLength_], copyParams, {false, 0, 0, 0});
    AscendC::DataCopyPad(expAvgSqLocal, expAvgSqGm[progress * ubLength_], copyParams, {false, 0, 0, 0});
    
    // 入队
    inQueueVar.EnQue(varLocal);
    inQueueGrad.EnQue(gradLocal);
    inQueueExpAvg.EnQue(expAvgLocal);
    inQueueExpAvgSq.EnQue(expAvgSqLocal);
}

template <typename T>
__aicore__ inline void MyApplyAdamw<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // 出队
    LocalTensor<T> varLocal = outQueueVar.DeQue<T>();
    LocalTensor<T> expAvgLocal = outQueueExpAvg.DeQue<T>();
    LocalTensor<T> expAvgSqLocal = outQueueExpAvgSq.DeQue<T>();
    
    // 从 UB 搬运到 GM
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    
    AscendC::DataCopyPad(varOutGm[progress * ubLength_], varLocal, copyParams);
    AscendC::DataCopyPad(expAvgOutGm[progress * ubLength_], expAvgLocal, copyParams);
    AscendC::DataCopyPad(expAvgSqOutGm[progress * ubLength_], expAvgSqLocal, copyParams);
    
    // 释放 tensor
    outQueueVar.FreeTensor(varLocal);
    outQueueExpAvg.FreeTensor(expAvgLocal);
    outQueueExpAvgSq.FreeTensor(expAvgSqLocal);
}

template <typename T>
__aicore__ inline void MyApplyAdamw<T>::Compute(int64_t currentNum)
{
    // 出队输入
    LocalTensor<T> varLocal = inQueueVar.DeQue<T>();
    LocalTensor<T> gradLocal = inQueueGrad.DeQue<T>();
    LocalTensor<T> expAvgLocal = inQueueExpAvg.DeQue<T>();
    LocalTensor<T> expAvgSqLocal = inQueueExpAvgSq.DeQue<T>();
    
    // 分配输出
    LocalTensor<T> varOutLocal = outQueueVar.AllocTensor<T>();
    LocalTensor<T> expAvgOutLocal = outQueueExpAvg.AllocTensor<T>();
    LocalTensor<T> expAvgSqOutLocal = outQueueExpAvgSq.AllocTensor<T>();
    
    // FP32 模式：直接计算
    // AdamW 正确公式: var = var - stepSize * (exp_avg_hat / (sqrt(exp_avg_sq_hat) + eps) + wd * var)
    if constexpr (std::is_same_v<T, float>) {
        // 获取临时 buffer
        LocalTensor<float> tmp1 = tmpBuf1.Get<float>();  // wd * var (权重衰减项)
        LocalTensor<float> tmp2 = tmpBuf2.Get<float>();  // (1 - beta1) * grad
        LocalTensor<float> tmp3 = tmpBuf3.Get<float>();  // grad^2
        LocalTensor<float> tmp4 = tmpBuf4.Get<float>();  // (1 - beta2) * grad^2
        LocalTensor<float> tmp5 = tmpBuf5.Get<float>();  // sqrt(v_hat) + eps
        LocalTensor<float> tmp6 = tmpBuf6.Get<float>();  // m_hat / (sqrt(v_hat) + eps)
        LocalTensor<float> tmp7 = tmpBuf7.Get<float>();  // update = m_hat/(sqrt(v_hat)+eps) + wd*var
        LocalTensor<float> tmp8 = tmpBuf8.Get<float>();  // intermediate
        LocalTensor<float> tmp9 = tmpBuf9.Get<float>();  // intermediate
        LocalTensor<float> tmp10 = tmpBuf10.Get<float>(); // intermediate
        
        // Step 1: 动量更新
        // exp_avg = beta1 * exp_avg + (1 - beta1) * grad
        Muls(tmp8, expAvgLocal, beta1_, currentNum);
        Muls(tmp2, gradLocal, 1.0f - beta1_, currentNum);
        Add(expAvgOutLocal, tmp8, tmp2, currentNum);
        
        // exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
        Mul(tmp3, gradLocal, gradLocal, currentNum);  // grad^2
        Muls(tmp9, expAvgSqLocal, beta2_, currentNum);
        Muls(tmp4, tmp3, 1.0f - beta2_, currentNum);
        Add(expAvgSqOutLocal, tmp9, tmp4, currentNum);
        
        // Step 2: 偏差修正
        // exp_avg_hat = exp_avg / biasCorrection1
        // exp_avg_sq_hat = exp_avg_sq / biasCorrection2
        Muls(tmp8, expAvgOutLocal, invBiasCorrection1_, currentNum);  // exp_avg_hat
        Muls(tmp10, expAvgSqOutLocal, invBiasCorrection2_, currentNum);  // exp_avg_sq_hat
        
        // Step 3: 计算梯度更新项
        // update = m_hat / (sqrt(v_hat) + eps)
        Sqrt(tmp5, tmp10, currentNum);  // sqrt(v_hat)
        Adds(tmp5, tmp5, eps_, currentNum);  // sqrt(v_hat) + eps
        Div(tmp6, tmp8, tmp5, currentNum);  // m_hat / (sqrt(v_hat) + eps)
        
        // Step 4: 计算权重衰减项
        // wd_term = wd * var
        Muls(tmp7, varLocal, wd_, currentNum);  // wd * var
        
        // Step 5: 计算总更新项
        // total_update = update + wd_term
        Add(tmp6, tmp6, tmp7, currentNum);  // m_hat/(sqrt(v_hat)+eps) + wd*var
        
        // Step 6: 参数更新
        // var = var - step_size * total_update
        Muls(tmp6, tmp6, stepSize_, currentNum);  // step_size * total_update
        Sub(varOutLocal, varLocal, tmp6, currentNum);  // var = var - step_size * total_update
    }
    // FP16/BF16 模式：转 FP32 计算
    // AdamW 正确公式: var = var - stepSize * (exp_avg_hat / (sqrt(exp_avg_sq_hat) + eps) + wd * var)
    else {
        // 获取 FP32 buffer
        LocalTensor<float> varFp32 = fp32BufVar.Get<float>();
        LocalTensor<float> gradFp32 = fp32BufGrad.Get<float>();
        LocalTensor<float> expAvgFp32 = fp32BufExpAvg.Get<float>();
        LocalTensor<float> expAvgSqFp32 = fp32BufExpAvgSq.Get<float>();
        
        // 获取临时 buffer
        LocalTensor<float> tmp1 = tmpBuf1.Get<float>();
        LocalTensor<float> tmp2 = tmpBuf2.Get<float>();
        LocalTensor<float> tmp3 = tmpBuf3.Get<float>();
        LocalTensor<float> tmp4 = tmpBuf4.Get<float>();
        LocalTensor<float> tmp5 = tmpBuf5.Get<float>();
        LocalTensor<float> tmp6 = tmpBuf6.Get<float>();
        LocalTensor<float> tmp7 = tmpBuf7.Get<float>();
        LocalTensor<float> tmp8 = tmpBuf8.Get<float>();
        LocalTensor<float> tmp9 = tmpBuf9.Get<float>();
        LocalTensor<float> tmp10 = tmpBuf10.Get<float>();
        
        // Step 0: 转换到 FP32
        Cast(varFp32, varLocal, RoundMode::CAST_NONE, currentNum);
        Cast(gradFp32, gradLocal, RoundMode::CAST_NONE, currentNum);
        Cast(expAvgFp32, expAvgLocal, RoundMode::CAST_NONE, currentNum);
        Cast(expAvgSqFp32, expAvgSqLocal, RoundMode::CAST_NONE, currentNum);
        
        // Step 1: 动量更新
        // exp_avg = beta1 * exp_avg + (1 - beta1) * grad
        Muls(tmp8, expAvgFp32, beta1_, currentNum);
        Muls(tmp2, gradFp32, 1.0f - beta1_, currentNum);
        Add(expAvgFp32, tmp8, tmp2, currentNum);
        
        // exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
        Mul(tmp3, gradFp32, gradFp32, currentNum);  // grad^2
        Muls(tmp9, expAvgSqFp32, beta2_, currentNum);
        Muls(tmp4, tmp3, 1.0f - beta2_, currentNum);
        Add(expAvgSqFp32, tmp9, tmp4, currentNum);
        
        // Step 2: 偏差修正
        // exp_avg_hat = exp_avg / biasCorrection1
        // exp_avg_sq_hat = exp_avg_sq / biasCorrection2
        Muls(tmp8, expAvgFp32, invBiasCorrection1_, currentNum);  // exp_avg_hat
        Muls(tmp10, expAvgSqFp32, invBiasCorrection2_, currentNum);  // exp_avg_sq_hat
        
        // Step 3: 计算梯度更新项
        // update = m_hat / (sqrt(v_hat) + eps)
        Sqrt(tmp5, tmp10, currentNum);  // sqrt(v_hat)
        Adds(tmp5, tmp5, eps_, currentNum);  // sqrt(v_hat) + eps
        Div(tmp6, tmp8, tmp5, currentNum);  // m_hat / (sqrt(v_hat) + eps)
        
        // Step 4: 计算权重衰减项
        // wd_term = wd * var
        Muls(tmp7, varFp32, wd_, currentNum);  // wd * var
        
        // Step 5: 计算总更新项
        // total_update = update + wd_term
        Add(tmp6, tmp6, tmp7, currentNum);  // m_hat/(sqrt(v_hat)+eps) + wd*var
        
        // Step 6: 参数更新
        // var = var - step_size * total_update
        Muls(tmp6, tmp6, stepSize_, currentNum);  // step_size * total_update
        Sub(varFp32, varFp32, tmp6, currentNum);  // var = var - step_size * total_update
        
        // Step 7: 转换回原类型
        Cast(varOutLocal, varFp32, RoundMode::CAST_ROUND, currentNum);
        Cast(expAvgOutLocal, expAvgFp32, RoundMode::CAST_ROUND, currentNum);
        Cast(expAvgSqOutLocal, expAvgSqFp32, RoundMode::CAST_ROUND, currentNum);
    }
    
    // 入队输出
    outQueueVar.EnQue<T>(varOutLocal);
    outQueueExpAvg.EnQue<T>(expAvgOutLocal);
    outQueueExpAvgSq.EnQue<T>(expAvgSqOutLocal);
    
    // 释放输入 tensor
    inQueueVar.FreeTensor(varLocal);
    inQueueGrad.FreeTensor(gradLocal);
    inQueueExpAvg.FreeTensor(expAvgLocal);
    inQueueExpAvgSq.FreeTensor(expAvgSqLocal);
}

template <typename T>
__aicore__ inline void MyApplyAdamw<T>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsMyApplyAdamw
#endif // MY_APPLY_ADAMW_H