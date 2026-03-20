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
 * \file pad_v3_grad_struct.h
 * \brief PadV3Grad Tiling Data structure definition
 *
 * 本文件定义了 PadV3Grad 算子的 Tiling 数据结构，用于在 Host 端计算并传递给 Kernel 端使用。
 *
 * PadV3Grad 是 PadV3 的反向传播算子，用于计算梯度。
 * 输入是 padding 后的张量，输出是去除 padding 后的原始张量。
 */

#ifndef PAD_V3_GRAD_STRUCT_H_
#define PAD_V3_GRAD_STRUCT_H_

#include <cstdint>

/**
 * @brief 最大支持的维度数
 *
 * PadV3Grad 最多支持 8 维张量的处理
 */
constexpr uint8_t PAD_MAX_DIMS_NUM = 8;

/**
 * @brief PadV3Grad Tiling 数据结构体
 *
 * 该结构体存储了 Kernel 端执行所需的所有 Tiling 参数，
 * 包括维度信息、形状、步长和 padding 参数。
 *
 * 维度合并后，实际有效的维度数为 dimNum，数组中只有前 dimNum 个元素有效。
 *
 * @note 所有数组长度均为 PAD_MAX_DIMS_NUM，未使用的维度填充为 0
 */
struct PadV3GradACTilingData {
    uint8_t dimNum;                       ///< 合并后的有效维度数
    uint64_t inShape[PAD_MAX_DIMS_NUM];   ///< 输入形状（合并后），即 padding 后的张量形状
    uint64_t outShape[PAD_MAX_DIMS_NUM];  ///< 输出形状（合并后），即原始张量形状 = inShape - leftPad - rightPad
    uint64_t inStride[PAD_MAX_DIMS_NUM];  ///< 输入步长，用于计算元素在内存中的偏移
    uint64_t outStride[PAD_MAX_DIMS_NUM]; ///< 输出步长，用于计算元素在内存中的偏移
    int64_t leftPad[PAD_MAX_DIMS_NUM];    ///< 左侧 padding 大小
    int64_t rightPad[PAD_MAX_DIMS_NUM];   ///< 右侧 padding 大小
};

/**
 * @brief PadV3Grad 编译信息结构体
 *
 * 用于存储编译时确定的平台信息（当前为空，预留扩展）
 */
struct PadV3GradCompileInfo {};

#endif
