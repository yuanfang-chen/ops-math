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
 * \file pad_v3_grad_tiling_arch35.h
 * \brief PadV3Grad Tiling class definition for arch35
 *
 * 本文件定义了 PadV3Grad 算子在 arch35 架构上的 Tiling 类。
 *
 * Tiling 类负责：
 * 1. 获取平台信息（核数、UB 大小等）
 * 2. 解析输入形状和属性（padding 模式、padding 值等）
 * 3. 执行维度合并优化
 * 4. 计算输出形状和步长
 * 5. 检查模式参数合法性
 * 6. 填充 Tiling 数据并设置 Tiling Key
 */

#ifndef PAD_V3_GRAD_TILING_ARCH35_H_
#define PAD_V3_GRAD_TILING_ARCH35_H_

#include "register/op_impl_registry.h"
#include "conversion/pad_v3_grad/op_kernel/arch35/pad_v3_grad_struct.h"
#include "conversion/pad_v3_grad/op_kernel/arch35/pad_v3_grad_tilingkey.h"
#include "platform/platform_ascendc.h"
#include "util/platform_util.h"
#include "util/math_util.h"

namespace optiling {

/**
 * @brief Padding 信息结构体
 *
 * 存储每个维度的前后 padding 大小
 */
struct padV3GradPaddingInfo {
    int64_t padFront[PAD_MAX_DIMS_NUM] = {0}; ///< 前向 padding（左侧/顶部）
    int64_t padBack[PAD_MAX_DIMS_NUM] = {0};  ///< 后向 padding（右侧/底部）
};

/**
 * @brief PadV3Grad Tiling 类
 *
 * 负责处理 PadV3Grad 算子的 Tiling 逻辑，包括：
 * - 平台信息获取
 * - 输入形状和属性解析
 * - 维度合并优化（针对不同模式有不同的合并策略）
 * - 输出形状和步长计算
 * - 模式参数合法性检查
 * - Tiling 数据填充
 *
 * ## DoTiling() 主流程
 * ```
 * DoTiling()
 *     ├── Init()                           // 初始化平台信息，获取 TilingData 指针
 *     ├── GetShapeAttrsInfo()              // 获取形状、属性和 padding 信息
 *     ├── 根据 mode 选择处理流程
 *     │   ├── constant: DimensionCollapse()
 *     │   └── 其他模式: DimensionCollapseMode()
 *     ├── ComputeAfterPaddingsAndStrides() // 计算输出形状和步长
 *     ├── CheckModeInputParam()            // 检查模式参数合法性
 *     ├── EmptyTensorCollapse() (如果需要)  // 空张量处理
 *     ├── DoTilingWithSIMT*()              // SIMT 分支选择
 *     ├── FillsAndPrintTilingData()        // 填充 tiling 数据
 *     └── 设置 blockDim, tilingKey, workspace
 * ```
 */
class PadV3GradACTiling {
private:
    // ============ 平台信息 ============
    uint32_t coreNum_{0}; ///< 可用的 AI Core 核数
    uint64_t ubSize_{0};  ///< UB（Unified Buffer）大小（字节）

    // ============ Tiling 参数 ============
    PadV3GradACTilingData* tilingData_{nullptr}; ///< 指向 Tiling 数据的指针
    uint64_t tilingKey_{0};                      ///< Tiling Key，用于选择 Kernel 实现
    uint8_t padMode_{TPL_MODE_REFLECT};          ///< Padding 模式，默认为 reflect
    bool isBigShape_{false};                     ///< 是否为大形状（数据量 > INT32_MAX）

    // ============ 形状和属性 ============
    uint8_t dimNum_{1};             ///< 合并后的维度数
    bool paddingContiguous_{true};  ///< Padding 数据是否为连续格式
    bool isEmptyTensor_{false};     ///< 是否为空张量（某个维度为 0）
    padV3GradPaddingInfo paddings_; ///< Padding 信息

    // ============ 计算中间结果 ============
    int64_t inShape_[PAD_MAX_DIMS_NUM] = {0};   ///< 输入形状（合并后）
    int64_t outShape_[PAD_MAX_DIMS_NUM] = {0};  ///< 输出形状（合并后）
    int64_t inStride_[PAD_MAX_DIMS_NUM] = {0};  ///< 输入步长
    int64_t outStride_[PAD_MAX_DIMS_NUM] = {0}; ///< 输出步长
    int64_t leftPad_[PAD_MAX_DIMS_NUM] = {0};   ///< 左侧 padding
    int64_t rightPad_[PAD_MAX_DIMS_NUM] = {0};  ///< 右侧 padding

    uint64_t inShapeSize_{0};  ///< 输入总元素数
    uint64_t outShapeSize_{0}; ///< 输出总元素数

    // ============ 上下文 ============
    gert::TilingContext* context_; ///< Tiling 上下文

public:
    /**
     * @brief 构造函数
     * @param context Tiling 上下文
     */
    explicit PadV3GradACTiling(gert::TilingContext* context) : context_(context) {};

    ~PadV3GradACTiling() = default;

    /**
     * @brief 执行 Tiling 计算
     * @return ge::graphStatus 执行状态
     */
    ge::graphStatus DoTiling();

private:
    /**
     * @brief 初始化平台信息和获取 TilingData 指针
     *
     * - 获取 AI Core 核数
     * - 获取 UB 大小
     * - 获取 TilingData 指针
     */
    ge::graphStatus Init();

    /**
     * @brief 获取输入形状和属性信息
     *
     * - 解析 padding 模式（constant/edge/reflect/symmetric/circular）
     * - 解析 padding 格式（contiguous/non-contiguous）
     * - 获取输入形状
     * - 获取 padding 值
     */
    ge::graphStatus GetShapeAttrsInfo();

    /**
     * @brief 解析 padding 值
     *
     * 支持两种 padding 格式：
     * - Contiguous: [left_0, right_0, left_1, right_1, ...]
     * - Non-contiguous: [left_0, left_1, ..., right_0, right_1, ...]
     *
     * @param paddingsValue padding 数据指针
     * @param inputDimNum 输入维度数
     */
    ge::graphStatus GetPaddings(const int64_t* paddingsValue, int64_t inputDimNum);

    /**
     * @brief Constant 模式的维度合并
     *
     * 算法思想：
     * - 仅合并连续的零 padding 维度
     * - 不消除任何 1 轴（因为 constant 模式下 1 轴也可能需要填充常量值）
     *
     * 合并条件：
     * 1. 当前维度和后续维度的 leftPad 和 rightPad 都为 0
     * 2. 合并后的形状 = 各维度形状之积
     * 3. 合并后的 padding = 0
     */
    void DimensionCollapse();

    /**
     * @brief 其他模式（edge/reflect/symmetric/circular）的维度合并
     *
     * 算法思想：
     * 1. 先消除输入=1且输出=1的维度（这些维度对结果无影响）
     * 2. 再合并连续的零 padding 维度
     *
     * 消除 1 轴的条件：
     * - inShape[i] == 1
     * - inShape[i] + leftPad[i] + rightPad[i] == 1（即输出也是 1）
     *
     * 合并零 padding 维度的条件：
     * - 当前维度的 leftPad 和 rightPad 都为 0
     * - 且后续连续维度的 leftPad 和 rightPad 也都是 0
     */
    void DimensionCollapseMode();

    /**
     * @brief 计算输出形状和步长
     *
     * 输出形状计算：
     * - outShape[i] = inShape[i] - leftPad[i] - rightPad[i]
     *
     * 步长计算（从后向前）：
     * - 最后一个维度的步长为 1
     * - stride[i] = stride[i+1] * shape[i+1]
     */
    void ComputeAfterPaddingsAndStrides();

    /**
     * @brief 空张量处理
     *
     * 当输入或输出形状包含 0 时，简化处理逻辑：
     * - 将所有维度合并为一维
     * - 设置统一的形状和步长
     */
    void EmptyTensorCollapse();

    /**
     * @brief SIMT 分支初始化
     *
     * 初始化 isBigShape_ 标志
     */
    void DoTilingWithSIMT();

    /**
     * @brief SIMT 大形状分支判断
     *
     * 根据数据大小选择不同的 kernel 实现：
     * - Normal 分支（isBigShape=false）：数据量 ≤ INT32_MAX，使用 int32 索引
     * - Large 分支（isBigShape=true）：数据量 > INT32_MAX，使用 int64 索引
     *
     * Mirror 模式（reflect + symmetric）需要额外的扩展空间，阈值更严格
     */
    void DoTilingWithSIMTLarge();

    /**
     * @brief 检查模式参数合法性
     *
     * 不同 padding 模式有不同的约束条件：
     * - Reflect: leftPad ≤ outShape - 1 且 rightPad ≤ outShape - 1
     * - Symmetric/Circular: leftPad ≤ outShape 且 rightPad ≤ outShape
     * - Edge: 当 outShape == 0 时，leftPad == 0 且 rightPad == 0
     */
    void CheckModeInputParam();

    /**
     * @brief 填充 Tiling 数据并打印日志
     *
     * 将计算得到的形状、步长、padding 等信息填充到 TilingData 结构体
     */
    void FillsAndPrintTilingData();
};

} // namespace optiling

#endif
