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
 * \file reduce_all.cpp
 * \brief ReduceAll kernel entry point
 * 
 * ReduceAll 算子沿指定轴对布尔张量执行逻辑与（AND）归约操作。
 * 实现方式: int8 → float16 → abs → reduce_min → int8
 */

#include "reduce_all.h"

/**
 * @brief Kernel 入口函数
 * @tparam schMode 数据类型模式 (0=int8)
 * @param x 输入布尔张量 (GM_ADDR)
 * @param axes 归约轴 (GM_ADDR, 未使用，在 tiling 阶段已处理)
 * @param y 输出结果 (GM_ADDR)
 * @param workspace 工作空间 (GM_ADDR)
 * @param tiling tiling 数据 (GM_ADDR)
 */
template <uint32_t schMode>
__global__ __aicore__ void reduce_all(GM_ADDR x, GM_ADDR axes, GM_ADDR y,
                                       GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ReduceAllTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReduceAllTilingData, tilingData, tiling);

    // schMode = 0 表示 int8 (bool) 类型
    if constexpr (schMode == REDUCE_ALL_KEY_INT8) {
        NsReduceAll::KernelReduceAll op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
