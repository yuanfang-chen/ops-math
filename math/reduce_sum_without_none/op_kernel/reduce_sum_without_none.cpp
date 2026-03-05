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
 * \file reduce_sum_without_none.cpp
 * \brief kernel entry for reduce_sum_without_none
 */

#include "arch32/reduce_sum_without_none.h"
#include "reduce_sum_without_none_tiling_data.h"  // 使用标准 C++ TilingData 定义
#include "arch32/reduce_sum_without_none.cpp"  // 包含模板实现

// Kernel 入口函数
extern "C" __global__ __aicore__ void reduce_sum_without_none(
    GM_ADDR x, GM_ADDR axes, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (g_coreType == AscendC::AIC) {
        return;
    }
    
    // 注册 Tiling 结构体（标准 C++ 方式）
    REGISTER_TILING_DEFAULT(optiling::ReduceSumWithoutNoneTilingData);
    
    // 获取 Tiling 数据
    GET_TILING_DATA(tilingData, tiling);
    
    // Phase 1: 仅支持 AR 全载模式 + FP32
    using D_T_X = float;
    
    // 实例化 Kernel 类
    ReduceSumWithoutNoneOp::KernelReduceSumWithoutNone<D_T_X> op;
    op.Init(x, y, tiling);
    
    // 执行 AR 全载模式
    op.ProcessARFullLoad();
}
