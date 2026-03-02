/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use the file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w_dag.h
 * \brief MyApplyAdamW DAG definition
 * 
 * MyApplyAdamW implements AdamW optimizer update:
 *   m_new = beta1 * m + (1 - beta1) * grad
 *   v_new = beta2 * v + (1 - beta2) * grad^2
 *   var_new = var - lr * (m_new / (sqrt(v_new) + epsilon) + weight_decay * var)
 */

#ifndef CANN_CUSTOM_OPS_MY_APPLY_ADAM_W_DAG_H
#define CANN_CUSTOM_OPS_MY_APPLY_ADAM_W_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

namespace MyApplyAdamWDag {

using namespace Ops::Base;

const int CAST_MODE_DEFAULT = 0;

// 自定义 AdamW 计算操作
// 使用 MicroAPI 实现向量化计算
template <typename T>
struct AdamWCompute {
    __aicore__ inline AdamWCompute(
        LocalTensor<T>& var_out, LocalTensor<T>& m_out, LocalTensor<T>& v_out,
        LocalTensor<T>& var_in, LocalTensor<T>& m_in, LocalTensor<T>& v_in, LocalTensor<T>& grad,
        float lr, float beta1, float beta2, float epsilon, float weight_decay,
        uint32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t dtypeSize = sizeof(T);
        uint32_t vl = VECTOR_REG_WIDTH / dtypeSize;
        uint16_t loopNum = CeilDivision(count, vl);

        __ubuf__ T* varInAddr = (__ubuf__ T*)var_in.GetPhyAddr();
        __ubuf__ T* mInAddr = (__ubuf__ T*)m_in.GetPhyAddr();
        __ubuf__ T* vInAddr = (__ubuf__ T*)v_in.GetPhyAddr();
        __ubuf__ T* gradAddr = (__ubuf__ T*)grad.GetPhyAddr();
        __ubuf__ T* varOutAddr = (__ubuf__ T*)var_out.GetPhyAddr();
        __ubuf__ T* mOutAddr = (__ubuf__ T*)m_out.GetPhyAddr();
        __ubuf__ T* vOutAddr = (__ubuf__ T*)v_out.GetPhyAddr();

        float oneMinusBeta1 = 1.0f - beta1;
        float oneMinusBeta2 = 1.0f - beta2;

        MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregVarIn;
        MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregMIn;
        MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregVIn;
        MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregGrad;
        MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregVarOut;
        MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregMOut;
        MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregVOut;
        // 临时寄存器
        MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregTmp1;
        MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregTmp2;
        MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregTmp3;
        MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregGradSq;
        MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregVSqrt;

        MicroAPI::MaskReg mask;

        __VEC_SCOPE__
        {
            uint32_t remaining = count;
            for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
                mask = MicroAPI::UpdateMask<T, MicroAPI::RegTraitNumOne>(remaining);

                // 加载输入数据
                MicroAPI::DataCopy(vregVarIn, (__ubuf__ T*)(varInAddr + loopIdx * vl));
                MicroAPI::DataCopy(vregMIn, (__ubuf__ T*)(mInAddr + loopIdx * vl));
                MicroAPI::DataCopy(vregVIn, (__ubuf__ T*)(vInAddr + loopIdx * vl));
                MicroAPI::DataCopy(vregGrad, (__ubuf__ T*)(gradAddr + loopIdx * vl));

                // 计算 m_new = beta1 * m + (1 - beta1) * grad
                MicroAPI::Mul(vregTmp1, vregMIn, beta1, mask);
                MicroAPI::Mul(vregTmp2, vregGrad, oneMinusBeta1, mask);
                MicroAPI::Add(vregMOut, vregTmp1, vregTmp2, mask);

                // 计算 v_new = beta2 * v + (1 - beta2) * grad^2
                MicroAPI::Mul(vregGradSq, vregGrad, vregGrad, mask);
                MicroAPI::Mul(vregTmp1, vregVIn, beta2, mask);
                MicroAPI::Mul(vregTmp2, vregGradSq, oneMinusBeta2, mask);
                MicroAPI::Add(vregVOut, vregTmp1, vregTmp2, mask);

                // 计算 var_new = var - lr * (m_new / (sqrt(v_new) + epsilon) + weight_decay * var)
                // sqrt(v_new)
                MicroAPI::Sqrt(vregVSqrt, vregVOut, mask);
                // sqrt(v_new) + epsilon
                MicroAPI::Adds(vregVSqrt, vregVSqrt, epsilon, mask);
                // m_new / (sqrt(v_new) + epsilon)
                MicroAPI::Div(vregTmp1, vregMOut, vregVSqrt, mask);
                // weight_decay * var
                MicroAPI::Mul(vregTmp2, vregVarIn, weight_decay, mask);
                // m_new / (sqrt(v_new) + epsilon) + weight_decay * var
                MicroAPI::Add(vregTmp3, vregTmp1, vregTmp2, mask);
                // lr * (...)
                MicroAPI::Mul(vregTmp1, vregTmp3, lr, mask);
                // var - lr * (...)
                MicroAPI::Sub(vregVarOut, vregVarIn, vregTmp1, mask);

                // 存储输出结果
                MicroAPI::DataCopy((__ubuf__ T*)(varOutAddr + loopIdx * vl), vregVarOut, mask);
                MicroAPI::DataCopy((__ubuf__ T*)(mOutAddr + loopIdx * vl), vregMOut, mask);
                MicroAPI::DataCopy((__ubuf__ T*)(vOutAddr + loopIdx * vl), vregVOut, mask);

                remaining -= vl;
            }
        }
#endif
    }
};

// 标量计算版本（用于尾块处理）
template <typename T>
struct AdamWComputeScalar {
    __aicore__ inline AdamWComputeScalar(
        LocalTensor<T>& var_out, LocalTensor<T>& m_out, LocalTensor<T>& v_out,
        LocalTensor<T>& var_in, LocalTensor<T>& m_in, LocalTensor<T>& v_in, LocalTensor<T>& grad,
        float lr, float beta1, float beta2, float epsilon, float weight_decay,
        uint32_t count)
    {
        float oneMinusBeta1 = 1.0f - beta1;
        float oneMinusBeta2 = 1.0f - beta2;
        
        for (uint32_t i = 0; i < count; i++) {
            float mVal = static_cast<float>(m_in.GetValue(i));
            float vVal = static_cast<float>(v_in.GetValue(i));
            float varVal = static_cast<float>(var_in.GetValue(i));
            float gradVal = static_cast<float>(grad.GetValue(i));
            
            // m_new = beta1 * m + (1 - beta1) * grad
            float mNew = beta1 * mVal + oneMinusBeta1 * gradVal;
            
            // v_new = beta2 * v + (1 - beta2) * grad^2
            float vNew = beta2 * vVal + oneMinusBeta2 * gradVal * gradVal;
            
            // var_new = var - lr * (m_new / (sqrt(v_new) + epsilon) + weight_decay * var)
            float sqrtV = sqrtf(vNew);
            float mDivV = mNew / (sqrtV + epsilon);
            float varNew = varVal - lr * (mDivV + weight_decay * varVal);
            
            m_out.SetValue(i, static_cast<T>(mNew));
            v_out.SetValue(i, static_cast<T>(vNew));
            var_out.SetValue(i, static_cast<T>(varNew));
        }
    }
};

template <typename T>
struct MyApplyAdamWDAG {
    using OpDag = void; // 占位，实际计算在 Kernel 中自定义处理
};

} // namespace MyApplyAdamWDag

#endif // CANN_CUSTOM_OPS_MY_APPLY_ADAM_W_DAG_H