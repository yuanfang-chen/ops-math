/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You can not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pad_v3_grad_apt.cpp
 * \brief PadV3Grad kernel entry
 *
 * 本文件是 PadV3Grad 算子的 Kernel 入口，负责：
 * 1. 初始化 workspace
 * 2. 注册 Tiling 数据结构
 * 3. 根据编译器生成的 Tiling Key 调用对应的 Kernel 实现
 *
 * ## Kernel 端使用 Tiling Data
 *
 * 在 Kernel 中可以通过以下方式访问 Tiling 数据：
 * ```cpp
 * auto dimNum = tilingData->dimNum;
 * auto inShape = tilingData->inShape;
 * auto outShape = tilingData->outShape;
 * auto inStride = tilingData->inStride;
 * auto outStride = tilingData->outStride;
 * auto leftPad = tilingData->leftPad;
 * auto rightPad = tilingData->rightPad;
 * ```
 *
 * ## 模板参数
 *
 * 编译器会根据 Tiling Key 生成以下模板参数组合的 Kernel 实例：
 * - ModeName: 0-4 (constant/edge/reflect/symmetric/circular)
 * - IsBigShape: true/false
 *
 * 共 5 × 2 = 10 个 Kernel 实例
 */

#include "kernel_operator.h"
#include "arch35/pad_v3_grad_struct.h"
#include "arch35/pad_v3_grad_tilingkey.h"

using namespace AscendC;

/**
 * @brief PadV3Grad Kernel 入口函数
 *
 * @param x         输入张量地址（padding 后的张量）
 * @param paddings  Padding 参数地址
 * @param y         输出张量地址（去除 padding 后的原始张量）
 * @param workspace 工作空间地址
 * @param tiling    Tiling 数据地址
 *
 * ## 执行流程
 *
 * 1. 检查 workspace 是否有效
 * 2. 设置系统 workspace
 * 3. 注册 Tiling 数据结构
 * 4. 编译器根据 Tiling Key 自动选择对应的模板实例执行
 *
 * ## 数据流
 *
 * ```
 * 输入 x (padding 后): [N, H+pad_top+pad_bottom, W+pad_left+pad_right, C]
 *                           |
 *                           | PadV3Grad (去除 padding)
 *                           v
 * 输出 y (原始):       [N, H, W, C]
 * ```
 */
extern "C" __global__ __aicore__ void pad_v3_grad(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // 检查 workspace 是否有效
    if (workspace == nullptr) {
        return;
    }

    // 设置系统 workspace，用于 Kernel 运行时使用
    SetSysWorkspace(workspace);

    // 声明任务类型为 AIV（AI Vector）专用
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // 注册 Tiling 数据结构，使 tilingData 指针可用
    // 注册后可以通过 tilingData->xxx 访问 Tiling 数据
    REGISTER_TILING_DEFAULT(PadV3GradACTilingData);
}
