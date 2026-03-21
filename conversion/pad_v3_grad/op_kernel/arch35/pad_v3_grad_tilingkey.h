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
 * \file pad_v3_grad_tilingkey.h
 * \brief PadV3Grad Tiling Key template parameter definition
 *
 * 本文件定义了 PadV3Grad 算子的模板参数系统，用于生成 Tiling Key。
 *
 * Tiling Key 是一个组合键，由多个模板参数按位组合而成，用于在编译时选择不同的 Kernel 实现。
 *
 * 模板参数：
 * - ModeName (3位): padding 模式 (0-4)
 * - IsBigShape (1位): 是否为大形状（数据量 > INT32_MAX）
 */

#ifndef PAD_V3_GRAD_TILINGKEY_H_
#define PAD_V3_GRAD_TILINGKEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

/**
 * @brief Padding 模式常量定义
 *
 * | 模式值 | 模式名称    | 描述                                      |
 * |--------|-------------|-------------------------------------------|
 * | 0      | constant    | 常量填充，填充值为指定的常量              |
 * | 1      | edge        | 边缘填充，使用边缘值填充                  |
 * | 2      | reflect     | 反射填充，以边缘为对称轴进行反射（默认）  |
 * | 3      | symmetric   | 对称填充，以边缘为对称中心进行对称        |
 * | 4      | circular    | 循环填充，使用输入的循环值填充            |
 */
#define TPL_MODE_CONSTANT 0
#define TPL_MODE_EDGE 1
#define TPL_MODE_REFLECT 2
#define TPL_MODE_SYMMETRIC 3
#define TPL_MODE_CIRCULAR 4

/**
 * @brief Tiling Key 模板参数声明
 *
 * 使用 AscendC 模板参数系统定义 Tiling Key 的组成：
 *
 * - ModeName: 3位无符号整数，取值范围 [0, 4]，表示 padding 模式
 * - IsBigShape: 1位布尔值，表示是否为大形状（数据量超过 INT32_MAX）
 *
 * Tiling Key 生成公式：tilingKey = (ModeName << 1) | IsBigShape
 *
 * 示例：
 * - reflect 模式 + 小形状: tilingKey = (2 << 1) | 0 = 4
 * - constant 模式 + 大形状: tilingKey = (0 << 1) | 1 = 1
 */
ASCENDC_TPL_ARGS_DECL(
    pad_v3_grad, ASCENDC_TPL_UINT_DECL(ModeName, 3, ASCENDC_TPL_UI_RANGE, 1, 0, 4),
    ASCENDC_TPL_BOOL_DECL(IsBigShape, 0, 1), );

/**
 * @brief Tiling Key 选择器
 *
 * 定义所有可能的 Tiling Key 组合，用于编译时生成对应的 Kernel 实例。
 *
 * 生成的 Kernel 实例数量 = 5 (模式数) × 2 (大/小形状) = 10 个
 */
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(ModeName, ASCENDC_TPL_UI_RANGE, 1, 0, 4), ASCENDC_TPL_BOOL_SEL(IsBigShape, 0, 1), ), );

#endif
