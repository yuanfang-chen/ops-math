/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use the file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 /**
 * \file my_apply_adam_w_struct.h
 * \brief MyApplyAdamW structure definitions for Ascend910B
 */

#ifndef CANN_CUSTOM_OPS_MY_APPLY_ADAM_W_STRUCT_ARCH32_H
#define CANN_CUSTOM_OPS_MY_APPLY_ADAM_W_STRUCT_ARCH32_H

#include <hi_math.h>
#include <sycl_types.h>
#include "ascend_macro.h"
#include "types/nd_tensor.h"

namespace MyApplyAdamW {

// 数据类型枚举（与Ascend910B支持的数据类型匹配）
enum DataTypeId {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2
};

// Tiling策略标识
enum TilingMode {
    SMALL_TENSOR = 0,
    MEDIUM_TENSOR = 1,
    LARGE_TENSOR = 2
};

// AdamW算子的Tiling数据结构
struct TilingData {
    int64_t total_num;        // 总元素数
    int64_t block_factor;     // 每核心处理元素数
    int64_t ub_factor;        // 每次UB处理元素数
    int32_t data_type;        // 数据类型标识 (0:fp32, 1:fp16, 2:bf16)
    int32_t tiling_mode;      // Tiling模式(0:小, 1:中, 2:大)
    float lr;                 // 学습率
    float beta1;              // 一阶矩衰减系数
    float beta2;              // 二阶矩衰减系数
    float epsilon;            // 平滑项
    float weight_decay;       // 权重衰减系数
};

// 计算参数
struct ComputeParams {
    float lr;
    float beta1;
    float beta2;
    float epsilon;
    float weight_decay;
};

// 输入/输出张量描述
struct TensorBundle {
    int64_t total_elements;     // 总元素数
    union {
        __gm__ float* var_data_f32;
        __gm__ half*   var_data_f16;
        __gm__ hifloat16_t* var_data_bf16;
    };
    union {
        __gm__ float* m_data_f32;
        __gm__ half*   m_data_f16;
        __gm__ hifloat16_t* m_data_bf16;
    };
    union {
        __gm__ float* v_data_f32;
        __gm__ half*   v_data_f16;
        __gm__ hifloat16_t* v_data_bf16;
    };
    union {
        __gm__ float* grad_data_f32;
        __gm__ half*   grad_data_f16;
        __gm__ hifloat16_t* grad_data_bf16;
    };
    __ai__ ComputeParams* params;  // 计산参数指针
    __ai__ TilingData* tiling_data;  // tiling数据指针
};

// Kernel内部状态
struct KernelState {
    int64_t local_tid;        // 局部线程ID
    int64_t local_elements;   // 当前线程处理的元素수
    int64_t global_offset;    // 当前线程处理的全局偏移
    int32_t data_type;        // 当前데이터类型
    ComputeParams params;     // 当前계산参数
};

} // namespace MyApplyAdamW

#endif // CANN_CUSTOM_OPS_MY_APPLY_ADAM_W_STRUCT_ARCH32_H