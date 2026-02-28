/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. 
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "arch32/apply_adamw_v3_dag.h"

using namespace AscendC;
using namespace ApplyAdamwV3Ns;

constexpr uint32_t FP16_TILING_KEY = 1;
constexpr uint32_t BF16_TILING_KEY = 2;
constexpr uint32_t FP32_TILING_KEY = 3;
constexpr uint32_t AMSGRAD_FP16_TILING_KEY = 11;
constexpr uint32_t AMSGRAD_BF16_TILING_KEY = 12;
constexpr uint32_t AMSGRAD_FP32_TILING_KEY = 13;

template <typename T>
__aicore__ inline void ProcessAdamW(GM_ADDR var, GM_ADDR m, GM_ADDR v, 
                                      GM_ADDR grad, GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
                                      GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    
    if (GetBlockIdx() >= tiling_data.usedCoreNum) {
        return;
    }
    
    ApplyAdamwV3Kernel<T> op;
    op.Init(var, m, v, grad, var_out, m_out, v_out,
            tiling_data.totalLength, tiling_data.tileLength, tiling_data.loopNumPerCore,
            tiling_data.beta1Power, tiling_data.beta2Power, tiling_data.lr,
            tiling_data.weightDecay, tiling_data.beta1, tiling_data.beta2,
            tiling_data.epsilon, tiling_data.maximizeFactor);
    op.Process();
}

extern "C" __global__ __aicore__ void apply_adamw_v3(GM_ADDR var, GM_ADDR m, GM_ADDR v,
                                                        GM_ADDR beta1_power, GM_ADDR beta2_power,
                                                        GM_ADDR lr, GM_ADDR weight_decay,
                                                        GM_ADDR beta1, GM_ADDR beta2,
                                                        GM_ADDR epsilon, GM_ADDR grad,
                                                        GM_ADDR max_grad_norm,
                                                        GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
                                                        GM_ADDR workspace, GM_ADDR tiling) {
    if (g_coreType == AscendC::AIC) {
        return;
    }
    
    // dtype 由编译器通过 -DDTYPE_VAR=xxx 选项定义
    // 每个 dtype (FP16/BF16/FP32) 有独立的二进制文件
    // tilingKey 只用于区分 maximize 属性 (0/1)，不需要在 kernel 中使用
    ProcessAdamW<DTYPE_VAR>(var, m, v, grad, var_out, m_out, v_out, tiling);
}
