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
 * \file pad_v3_grad_tiling_arch35.cpp
 * \brief PadV3Grad Tiling implementation for arch35
 *
 * 本文件实现了 PadV3Grad 算子在 arch35 架构上的 Tiling 逻辑。
 *
 * ## 算法概述
 *
 * PadV3Grad 是 PadV3 的反向传播算子，用于从 padding 后的张量恢复原始张量。
 * 核心处理流程包括：
 *
 * 1. **维度合并优化**：减少循环层数，提高并行度
 *    - Constant 模式：仅合并零 padding 维度
 *    - 其他模式：先消除 1 轴，再合并零 padding 维度
 *
 * 2. **模式参数检查**：不同 padding 模式有不同的约束条件
 *    - Reflect: padding 不能超过 outShape - 1
 *    - Symmetric/Circular: padding 不能超过 outShape
 *    - Edge: 空输出时 padding 必须为 0
 *
 * 3. **SIMT 分支选择**：根据数据量选择不同的 kernel 实现
 *    - Normal: 数据量 ≤ INT32_MAX
 *    - Large: 数据量 > INT32_MAX
 *
 * 4. **空张量处理**：简化边界条件判断
 */

#include "pad_v3_grad_tiling_arch35.h"
#include "log/log.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include <algorithm>
#include <climits>
#include <string>

namespace optiling {

// ============ 常量定义 ============

/// 属性索引：padding 模式
constexpr size_t ATTR_IDX_MODE = 0;
/// 属性索引：padding 数据是否为连续格式
constexpr size_t ATTR_IDX_PADDING_CONTIGUOUS = 1;
/// Workspace 大小：16MB
constexpr size_t WORKSPACE_SIZE = 16 * 1024 * 1024;
/// INT32 最大值，用于判断是否为大形状
constexpr int64_t MAX_UINT32_NUM = std::numeric_limits<int32_t>::max();

/**
 * @brief 将数组转换为字符串，用于日志输出
 *
 * @tparam T 数组元素类型
 * @param value 数组指针
 * @param size 数组大小
 * @return std::string 格式化的字符串，如 "[1,2,3,]"
 */
template <typename T>
static std::string ToString(const T* value, size_t size)
{
    std::string r = "[";
    for (size_t i = 0; i < size; i++) {
        r = r + std::to_string(value[i]) + ",";
    }
    return r + "]";
}

// ============ Init() 实现 ============

/**
 * @brief 初始化平台信息和获取 TilingData 指针
 *
 * 执行步骤：
 * 1. 获取平台信息（PlatformAscendC）
 * 2. 获取 AI Core 核数（用于多核并行）
 * 3. 获取 UB 大小（用于数据切分）
 * 4. 获取 TilingData 指针（用于填充 tiling 数据）
 *
 * @return ge::graphStatus 成功返回 GRAPH_SUCCESS，失败返回 GRAPH_FAILED
 */
ge::graphStatus PadV3GradACTiling::Init()
{
    // 获取平台信息
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    // 获取 AI Core 核数
    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum_ == 0, OP_LOGE(context_, "coreNum is 0"), return ge::GRAPH_FAILED);

    // 获取 UB 大小
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    OP_CHECK_IF(ubSize_ == 0, OP_LOGE(context_, "ubSize is 0"), return ge::GRAPH_FAILED);

    // 获取 TilingData 指针，后续直接通过指针赋值
    tilingData_ = context_->GetTilingData<PadV3GradACTilingData>();
    OP_CHECK_IF(tilingData_ == nullptr, OP_LOGE(context_, "tilingData is nullptr"), return ge::GRAPH_FAILED);

    OP_LOGD(context_, "platform info: coreNum=%u, ubSize=%lu", coreNum_, ubSize_);
    return ge::GRAPH_SUCCESS;
}

// ============ GetShapeAttrsInfo() 实现 ============

/**
 * @brief 获取输入形状和属性信息
 *
 * 执行步骤：
 * 1. 解析 padding 模式字符串，转换为枚举值
 * 2. 解析 padding 数据格式（contiguous/non-contiguous）
 * 3. 获取输入张量形状，检测是否为空张量
 * 4. 获取 padding 值并解析为 leftPad/rightPad
 *
 * @return ge::graphStatus 成功返回 GRAPH_SUCCESS，失败返回 GRAPH_FAILED
 */
ge::graphStatus PadV3GradACTiling::GetShapeAttrsInfo()
{
    // ========== 1. 解析 padding 模式 ==========
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    auto* mode = attrs->GetAttrPointer<char>(ATTR_IDX_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, mode);
    std::string modeStr(mode);

    // 根据模式字符串设置 padMode_
    if (modeStr == "constant") {
        padMode_ = TPL_MODE_CONSTANT;
    } else if (modeStr == "edge") {
        padMode_ = TPL_MODE_EDGE;
    } else if (modeStr == "reflect") {
        padMode_ = TPL_MODE_REFLECT;
    } else if (modeStr == "symmetric") {
        padMode_ = TPL_MODE_SYMMETRIC;
    } else if (modeStr == "circular") {
        padMode_ = TPL_MODE_CIRCULAR;
    } else {
        OP_LOGE(context_, "unsupported mode: %s", modeStr.c_str());
        return ge::GRAPH_FAILED;
    }

    // ========== 2. 解析 padding 数据格式 ==========
    auto* paddingContiguous = attrs->GetAttrPointer<bool>(ATTR_IDX_PADDING_CONTIGUOUS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, paddingContiguous);
    paddingContiguous_ = *paddingContiguous;

    // ========== 3. 获取输入形状 ==========
    auto inputShapePtr = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputShapePtr);
    auto inputShapeVal = inputShapePtr->GetStorageShape();
    dimNum_ = static_cast<uint8_t>(inputShapeVal.GetDimNum());
    OP_CHECK_IF(
        dimNum_ > PAD_MAX_DIMS_NUM, OP_LOGE(context_, "dimNum %u exceeds max %u", dimNum_, PAD_MAX_DIMS_NUM),
        return ge::GRAPH_FAILED);

    // 遍历各维度，获取形状值，检测空张量
    for (uint8_t i = 0; i < dimNum_; i++) {
        int64_t dim = inputShapeVal.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context_, "dim[%u] is negative: %ld", i, dim), return ge::GRAPH_FAILED);
        inShape_[i] = dim;
        if (dim == 0) {
            isEmptyTensor_ = true; // 标记为空张量
        }
    }

    // ========== 4. 获取 padding 值 ==========
    auto paddingsShapePtr = context_->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, paddingsShapePtr);
    auto paddingsShape = paddingsShapePtr->GetStorageShape();
    int64_t paddingsNum = paddingsShape.GetShapeSize();
    auto paddingsTensor = context_->GetInputTensor(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, paddingsTensor);
    const int64_t* paddingsValue = paddingsTensor->GetData<int64_t>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, paddingsValue);
    OP_CHECK_IF(
        paddingsNum != dimNum_ * 2, OP_LOGE(context_, "paddings num %ld != dimNum %u * 2", paddingsNum, dimNum_),
        return ge::GRAPH_FAILED);

    return GetPaddings(paddingsValue, dimNum_);
}

/**
 * @brief 解析 padding 值
 *
 * 支持两种 padding 数据格式：
 *
 * **Contiguous 格式**（paddingContiguous = true）：
 * ```
 * paddings = [[left_0, right_0], [left_1, right_1], ..., [left_n, right_n]]
 * 存储顺序：[left_0, right_0, left_1, right_1, ..., left_n, right_n]
 * 索引公式：left_i  = paddings[i * 2]
 *          right_i = paddings[i * 2 + 1]
 * ```
 *
 * **Non-contiguous 格式**（paddingContiguous = false）：
 * ```
 * paddings = [[left_0, right_0], [left_1, right_1], ..., [left_n, right_n]]
 * 存储顺序：[left_0, left_1, ..., left_n, right_0, right_1, ..., right_n]
 * 索引公式：left_i  = paddings[i]
 *          right_i = paddings[i + dimNum]
 * ```
 *
 * @param paddingsValue padding 数据指针
 * @param inputDimNum 输入维度数
 * @return ge::graphStatus 成功返回 GRAPH_SUCCESS
 */
ge::graphStatus PadV3GradACTiling::GetPaddings(const int64_t* paddingsValue, int64_t inputDimNum)
{
    // 根据格式设置索引系数
    int64_t indexCof = 1;
    int64_t indexOffset = inputDimNum;

    if (paddingContiguous_) {
        // Contiguous 格式：[left_0, right_0, left_1, right_1, ...]
        indexCof = 2;
        indexOffset = 1;
    }
    // Non-contiguous 格式：[left_0, left_1, ..., right_0, right_1, ...]
    // 使用默认值：indexCof = 1, indexOffset = inputDimNum

    // 解析每个维度的 padding 值
    for (int64_t i = 0; i < inputDimNum; i++) {
        paddings_.padFront[i] = paddingsValue[i * indexCof];
        paddings_.padBack[i] = paddingsValue[i * indexCof + indexOffset];
        leftPad_[i] = paddings_.padFront[i];
        rightPad_[i] = paddings_.padBack[i];
    }
    return ge::GRAPH_SUCCESS;
}

// ============ DimensionCollapse() 实现 ============

/**
 * @brief Constant 模式的维度合并
 *
 * 算法思想：
 * - 仅合并**连续的零 padding 维度**
 * - 不消除任何 1 轴（因为 constant 模式下 1 轴也可能需要填充常量值）
 *
 * 合并条件：
 * 1. 当前维度和后续维度的 leftPad 和 rightPad 都为 0
 * 2. 合并后的形状 = 各维度形状之积
 * 3. 合并后的 padding = 0（因为所有被合并维度的 padding 都是 0）
 *
 * 示例：
 * ```
 * 原始维度：dimNum=4, inShape=[2, 3, 4, 5], leftPad=[1, 0, 0, 2], rightPad=[1, 0, 0, 2]
 * 合并后：  dimNum=2, inShape=[2, 12, 5],     leftPad=[1, 0, 2],    rightPad=[1, 0, 2]
 * 说明：第1、2维（索引1、2）的 padding 都是 0，合并为 3*4=12
 * ```
 */
void PadV3GradACTiling::DimensionCollapse()
{
    int64_t fastDim = 0; // 快指针：遍历原始维度
    int64_t slowDim = 0; // 慢指针：记录合并后的维度位置
    int64_t originalRank = dimNum_;
    dimNum_ = 0;

    while (fastDim < originalRank) {
        // 初始化当前合并块的形状和 padding
        int64_t collapsedShape = inShape_[fastDim];
        int64_t collapsedPadFront = leftPad_[fastDim];
        int64_t collapsedPadBack = rightPad_[fastDim];
        fastDim++;

        // 合并连续的零 padding 维度
        while (fastDim < originalRank && leftPad_[fastDim] == 0 && rightPad_[fastDim] == 0) {
            collapsedShape *= inShape_[fastDim];
            // collapsedPadFront 和 collapsedPadBack 保持不变（因为都是 0）
            fastDim++;
        }

        // 保存合并后的维度信息
        inShape_[slowDim] = collapsedShape;
        leftPad_[slowDim] = collapsedPadFront;
        rightPad_[slowDim] = collapsedPadBack;
        slowDim++;
        dimNum_++;
    }
}

// ============ DimensionCollapseMode() 实现 ============

/**
 * @brief 其他模式（edge/reflect/symmetric/circular）的维度合并
 *
 * 算法思想：
 * 1. 先消除**输入=1且输出=1的维度**（这些维度对结果无影响）
 * 2. 再合并**连续的零 padding 维度**
 *
 * 消除 1 轴的条件：
 * - `inShape[i] == 1`
 * - `inShape[i] + leftPad[i] + rightPad[i] == 1`（即输出也是 1）
 *
 * 合并零 padding 维度的条件：
 * - 当前维度的 leftPad 和 rightPad 都为 0
 * - **且后续连续维度的 leftPad 和 rightPad 也都是 0**
 *
 * 特殊情况处理：
 * - 如果所有维度都被消除（全 1 且无 pad），保留一个维度：`dimNum=1, inShape[0]=1, leftPad[0]=0, rightPad[0]=0`
 *
 * 示例：
 * ```
 * 原始维度：dimNum=4, inShape=[2, 1, 4, 5], leftPad=[1, 0, 0, 2], rightPad=[1, 0, 0, 2]
 * 步骤1（消除1轴）：dimNum=3, inShape=[2, 4, 5], leftPad=[1, 0, 2], rightPad=[1, 0, 2]
 *                   说明：第1维（索引1）输入=1，输出=1+0+0=1，消除
 * 步骤2（合并）：    dimNum=2, inShape=[2, 20, 5], leftPad=[1, 0, 2], rightPad=[1, 0, 2]
 *                   说明：第1、2维（索引1、2）的 padding 都是 0，合并为 4*5=20
 * ```
 */
void PadV3GradACTiling::DimensionCollapseMode()
{
    int64_t fastDim = 0;
    int64_t slowDim = 0;
    int64_t originalRank = dimNum_;
    dimNum_ = 0;

    while (fastDim < originalRank) {
        // ========== 步骤1：消除 1 轴 ==========
        // 如果输入=1且输出=1，则跳过该维度
        if (inShape_[fastDim] == 1 && inShape_[fastDim] + leftPad_[fastDim] + rightPad_[fastDim] == 1) {
            fastDim++;
            continue;
        }

        // ========== 步骤2：合并零 padding 维度 ==========
        int64_t collapsedShape = inShape_[fastDim];
        int64_t collapsedPadFront = leftPad_[fastDim];
        int64_t collapsedPadBack = rightPad_[fastDim];
        fastDim++;

        // 合并连续的零 padding 维度
        while (fastDim < originalRank && leftPad_[fastDim] == 0 && rightPad_[fastDim] == 0) {
            collapsedShape *= inShape_[fastDim];
            fastDim++;
        }

        // 保存合并后的维度信息
        inShape_[slowDim] = collapsedShape;
        leftPad_[slowDim] = collapsedPadFront;
        rightPad_[slowDim] = collapsedPadBack;
        slowDim++;
        dimNum_++;
    }

    // ========== 特殊情况：所有维度都被消除 ==========
    // 保留一个维度，形状为 1，padding 为 0
    if (dimNum_ == 0) {
        dimNum_ = 1;
        inShape_[0] = 1;
        leftPad_[0] = 0;
        rightPad_[0] = 0;
    }
}

// ============ ComputeAfterPaddingsAndStrides() 实现 ============

/**
 * @brief 计算输出形状和步长
 *
 * 输出形状计算：
 * - PadV3Grad 是反向传播，输出形状 = 输入形状 - 左padding - 右padding
 * - 公式：`outShape[i] = inShape[i] - leftPad[i] - rightPad[i]`
 *
 * 步长计算：
 * - 步长表示在该维度上移动一个元素需要跳过多少个数据
 * - 从后向前计算，最后一个维度的步长为 1
 * - 公式：`stride[i] = stride[i+1] * shape[i+1]`
 *
 * 示例：
 * ```
 * 输入：dimNum=2, inShape=[6, 4], leftPad=[1, 2], rightPad=[1, 2]
 *
 * 计算过程（从后向前）：
 * i=1: outShape[1] = 4 - 2 - 2 = 0
 *      inStride[1] = 1, inShapeSize = 1*4 = 4
 *      outStride[1] = 1, outShapeSize = 1*0 = 0
 *
 * i=0: outShape[0] = 6 - 1 - 1 = 4
 *      inStride[0] = 4, inShapeSize = 4*6 = 24
 *      outStride[0] = 0, outShapeSize = 0*4 = 0
 *
 * 结果：outShape=[4, 0], inStride=[4, 1], outStride=[0, 1]
 * ```
 */
void PadV3GradACTiling::ComputeAfterPaddingsAndStrides()
{
    inShapeSize_ = 1;
    outShapeSize_ = 1;

    // 从后向前遍历各维度
    for (int32_t i = dimNum_ - 1; i >= 0; i--) {
        // 计算输出形状：outShape = inShape - leftPad - rightPad
        int64_t outShapeV = inShape_[i] - leftPad_[i] - rightPad_[i];
        OP_CHECK_IF(
            outShapeV < 0,
            OP_LOGE(context_, "outShape[%d] = %ld - %ld - %ld < 0", i, inShape_[i], leftPad_[i], rightPad_[i]), return);

        outShape_[i] = outShapeV;

        // 设置当前维度的步长（当前的总大小就是步长）
        inStride_[i] = static_cast<int64_t>(inShapeSize_);
        // 累乘计算总大小
        inShapeSize_ *= static_cast<uint64_t>(inShape_[i]);

        outStride_[i] = static_cast<int64_t>(outShapeSize_);
        outShapeSize_ *= static_cast<uint64_t>(outShape_[i]);
    }
}

// ============ CheckModeInputParam() 实现 ============

/**
 * @brief 检查模式参数合法性
 *
 * 不同 padding 模式有不同的约束条件，需要在 tiling 阶段进行合法性检查。
 *
 * **Reflect 模式**：
 * - 约束：`leftPad ≤ outShape - 1` 且 `rightPad ≤ outShape - 1`
 * - 原因：reflect 以边缘为对称轴，需要至少一个元素作为镜像基准
 * - 公式：`leftPad - outShape + 1 ≤ 0` 且 `rightPad - outShape + 1 ≤ 0`
 *
 * **Symmetric 模式**：
 * - 约束：`leftPad ≤ outShape` 且 `rightPad ≤ outShape`
 * - 原因：symmetric 以边缘为对称中心，可以包含边缘元素本身
 * - 公式：`leftPad - outShape ≤ 0` 且 `rightPad - outShape ≤ 0`
 *
 * **Circular 模式**：
 * - 约束：`leftPad ≤ outShape` 且 `rightPad ≤ outShape`
 * - 原因：circular 使用循环填充，padding 不能超过可循环的数据长度
 * - 公式：`leftPad - outShape ≤ 0` 且 `rightPad - outShape ≤ 0`
 *
 * **Edge 模式**：
 * - 约束：当 `outShape == 0` 时，`leftPad == 0` 且 `rightPad == 0`
 * - 原因：当输出为空时，没有边缘值可以使用
 */
void PadV3GradACTiling::CheckModeInputParam()
{
    for (uint8_t i = 0; i < dimNum_; i++) {
        int64_t inShapeV = inShape_[i];
        int64_t padFront = leftPad_[i];
        int64_t padBack = rightPad_[i];
        int64_t outShapeV = inShapeV - padFront - padBack;

        // 计算 padding 与输出形状的差值
        int64_t leftsubin = padFront - outShapeV;
        int64_t rightsubin = padBack - outShapeV;

        // Reflect 模式：padding 不能大于 outShape - 1
        if (padMode_ == TPL_MODE_REFLECT) {
            OP_CHECK_IF(
                leftsubin + 1 > 0 || rightsubin + 1 > 0,
                OP_LOGE(context_, "reflect mode: padding exceeds limit at dim %u", i), return);
        }
        // Symmetric/Circular 模式：padding 不能大于 outShape
        else if (padMode_ == TPL_MODE_SYMMETRIC || padMode_ == TPL_MODE_CIRCULAR) {
            OP_CHECK_IF(
                leftsubin > 0 || rightsubin > 0,
                OP_LOGE(context_, "symmetric/circular mode: padding exceeds limit at dim %u", i), return);
        }
        // Edge 模式：outShape=0 时，padding 必须为 0
        else if (padMode_ == TPL_MODE_EDGE) {
            OP_CHECK_IF(
                outShapeV == 0 && (padFront != 0 || padBack != 0),
                OP_LOGE(context_, "edge mode: outShape is 0 but padding is not 0 at dim %u", i), return);
        }
    }
}

// ============ EmptyTensorCollapse() 实现 ============

/**
 * @brief 空张量处理
 *
 * 当输入或输出形状包含 0 时，简化处理逻辑，避免复杂的边界条件判断。
 *
 * 处理策略：
 * - 将所有维度合并为一维
 * - 设置统一的形状：输入为 0，输出为总大小
 * - 设置统一的步长：均为 1
 * - 设置 padding：均为 0
 *
 * 优点：
 * - 简化 kernel 端的边界条件判断
 * - 避免多维度循环中的空张量检查
 * - 提高代码可读性和维护性
 */
void PadV3GradACTiling::EmptyTensorCollapse()
{
    dimNum_ = 1;
    inShape_[0] = 0;                                    // 输入为空
    outShape_[0] = static_cast<int64_t>(outShapeSize_); // 输出总大小（可能为 0）
    inStride_[0] = 1;
    outStride_[0] = 1;
    leftPad_[0] = 0;
    rightPad_[0] = 0;
}

// ============ DoTilingWithSIMT() 实现 ============

/**
 * @brief SIMT 分支初始化
 *
 * 初始化 isBigShape_ 标志为 false。
 * 后续会在 DoTilingWithSIMTLarge() 中根据数据量更新此标志。
 */
void PadV3GradACTiling::DoTilingWithSIMT()
{
    isBigShape_ = false;
}

// ============ DoTilingWithSIMTLarge() 实现 ============

/**
 * @brief SIMT 大形状分支判断
 *
 * 根据数据大小选择不同的 kernel 实现：
 *
 * **Normal 分支**（isBigShape=false）：
 * - 数据量 ≤ INT32_MAX
 * - 使用 int32 索引，效率更高
 *
 * **Large 分支**（isBigShape=true）：
 * - 数据量 > INT32_MAX
 * - 使用 int64 索引，支持大数据
 *
 * **判断逻辑**：
 *
 * Edge / Circular / Constant 模式：
 * ```cpp
 * isBigShape_ = false
 * if (inShapeSize_ > INT32_MAX || outShapeSize_ > INT32_MAX):
 *     isBigShape_ = true
 * ```
 *
 * Mirror 模式（reflect + symmetric）：
 * ```cpp
 * isBigShape_ = false
 * // Mirror 模式需要额外的扩展空间，阈值更严格
 * if (inShapeSize_ * 2 + 1 > INT32_MAX || outShapeSize_ * 2 + 1 > INT32_MAX):
 *     isBigShape_ = true
 * ```
 */
void PadV3GradACTiling::DoTilingWithSIMTLarge()
{
    // Mirror 模式（reflect + symmetric）需要额外的扩展空间，阈值更严格
    if (padMode_ == TPL_MODE_REFLECT || padMode_ == TPL_MODE_SYMMETRIC) {
        if (inShapeSize_ * 2 + 1 > static_cast<uint64_t>(MAX_UINT32_NUM) ||
            outShapeSize_ * 2 + 1 > static_cast<uint64_t>(MAX_UINT32_NUM)) {
            isBigShape_ = true;
        }
    } else {
        // Edge / Circular / Constant 模式
        if (inShapeSize_ > static_cast<uint64_t>(MAX_UINT32_NUM) ||
            outShapeSize_ > static_cast<uint64_t>(MAX_UINT32_NUM)) {
            isBigShape_ = true;
        }
    }
}

// ============ FillsAndPrintTilingData() 实现 ============

/**
 * @brief 填充 Tiling 数据并打印日志
 *
 * 将计算得到的形状、步长、padding 等信息填充到 TilingData 结构体。
 *
 * 填充规则：
 * - 前 dimNum 个元素填充实际值
 * - 后续元素填充为 0（保证数组初始化完整）
 *
 * 日志输出：
 * - dimNum
 * - inShape、outShape、inStride、outStride、leftPad、rightPad
 * - tilingKey、modeName、isBigShape
 */
void PadV3GradACTiling::FillsAndPrintTilingData()
{
    // 填充 dimNum
    tilingData_->dimNum = dimNum_;

    // 填充各数组
    for (uint8_t i = 0; i < PAD_MAX_DIMS_NUM; i++) {
        if (i < dimNum_) {
            // 有效维度：填充实际值
            tilingData_->inShape[i] = static_cast<uint64_t>(inShape_[i]);
            tilingData_->outShape[i] = static_cast<uint64_t>(outShape_[i]);
            tilingData_->inStride[i] = static_cast<uint64_t>(inStride_[i]);
            tilingData_->outStride[i] = static_cast<uint64_t>(outStride_[i]);
            tilingData_->leftPad[i] = leftPad_[i];
            tilingData_->rightPad[i] = rightPad_[i];
        } else {
            // 无效维度：填充为 0
            tilingData_->inShape[i] = 0;
            tilingData_->outShape[i] = 0;
            tilingData_->inStride[i] = 0;
            tilingData_->outStride[i] = 0;
            tilingData_->leftPad[i] = 0;
            tilingData_->rightPad[i] = 0;
        }
    }

    // 打印日志
    OP_LOGI(
        context_, "tilingData: dimNum=%u, inShape=%s, outShape=%s, inStride=%s, outStride=%s, leftPad=%s, rightPad=%s",
        dimNum_, ToString(tilingData_->inShape, dimNum_).c_str(), ToString(tilingData_->outShape, dimNum_).c_str(),
        ToString(tilingData_->inStride, dimNum_).c_str(), ToString(tilingData_->outStride, dimNum_).c_str(),
        ToString(tilingData_->leftPad, dimNum_).c_str(), ToString(tilingData_->rightPad, dimNum_).c_str());
    OP_LOGI(context_->GetNodeName(), "tilingKey=%lu, modeName=%d, isBigShape=%d", tilingKey_, padMode_, isBigShape_);
}

// ============ DoTiling() 实现 ============

/**
 * @brief 执行 Tiling 计算（主入口）
 *
 * 主流程：
 * ```
 * DoTiling()
 *     ├── Init()                                    // 初始化平台信息
 *     ├── GetShapeAttrsInfo()                       // 获取形状、属性和 padding 信息
 *     ├── 根据 mode 选择处理流程
 *     │   ├── constant: DimensionCollapse()
 *     │   └── 其他: DimensionCollapseMode()
 *     ├── ComputeAfterPaddingsAndStrides()          // 计算输出形状和步长
 *     ├── CheckModeInputParam()                     // 检查模式参数合法性
 *     ├── EmptyTensorCollapse() (如果需要)           // 空张量处理
 *     ├── DoTilingWithSIMT()                        // SIMT 初始化
 *     ├── DoTilingWithSIMTLarge()                   // SIMT 大形状判断
 *     ├── FillsAndPrintTilingData()                 // 填充 tiling 数据
 *     └── 设置 blockDim, tilingKey, workspace
 * ```
 *
 * @return ge::graphStatus 成功返回 GRAPH_SUCCESS，失败返回 GRAPH_FAILED
 */
ge::graphStatus PadV3GradACTiling::DoTiling()
{
    OP_LOGD(context_, "PadV3GradACTiling DoTiling begin.");

    // ========== 步骤1：初始化 ==========
    auto ret = Init();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "Init failed"), return ge::GRAPH_FAILED);

    // ========== 步骤2：获取形状和属性信息 ==========
    ret = GetShapeAttrsInfo();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "GetShapeAttrsInfo failed"), return ge::GRAPH_FAILED);

    // ========== 步骤3：维度合并 ==========
    // Constant 模式使用简单的维度合并，其他模式需要消除 1 轴
    if (padMode_ == TPL_MODE_CONSTANT) {
        DimensionCollapse();
    } else {
        DimensionCollapseMode();
    }

    // ========== 步骤4：计算输出形状和步长 ==========
    ComputeAfterPaddingsAndStrides();

    // ========== 步骤5：检查模式参数合法性 ==========
    CheckModeInputParam();

    // ========== 步骤6：空张量处理 ==========
    if (isEmptyTensor_) {
        EmptyTensorCollapse();
    }

    // ========== 步骤7：SIMT 分支选择 ==========
    DoTilingWithSIMT();
    DoTilingWithSIMTLarge();

    // ========== 步骤8：填充 Tiling 数据 ==========
    FillsAndPrintTilingData();

    // ========== 步骤9：设置 Tiling 参数 ==========
    // 生成 Tiling Key
    tilingKey_ = GET_TPL_TILING_KEY(padMode_, isBigShape_);
    context_->SetTilingKey(tilingKey_);

    // 设置 blockDim（当前使用单核）
    context_->SetBlockDim(1);

    // 设置 workspace 大小
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = WORKSPACE_SIZE;

    return ge::GRAPH_SUCCESS;
}

// ============ 注册 Tiling 函数 ============

/**
 * @brief PadV3Grad 算子的 Tiling 函数
 *
 * 创建 Tiling 对象并执行 DoTiling()
 *
 * @param context Tiling 上下文
 * @return ge::graphStatus 执行状态
 */
static ge::graphStatus Tiling4PadV3Grad(gert::TilingContext* context)
{
    PadV3GradACTiling tiling(context);
    return tiling.DoTiling();
}

/**
 * @brief PadV3Grad 算子的 Tiling 预处理函数
 *
 * 用于编译时获取平台信息（当前为空实现）
 *
 * @param context Tiling 解析上下文
 * @return ge::graphStatus 执行状态
 */
static ge::graphStatus TilingPrepare4PadV3Grad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 注册 PadV3Grad 算子的 Tiling 接口
 *
 * 将 Tiling4PadV3Grad 和 TilingPrepare4PadV3Grad 注册到算子实现框架
 */
// IMPL_OP_OPTILING(pad_v3_grad).Tiling(Tiling4PadV3Grad).TilingParse<PadV3GradCompileInfo>(TilingPrepare4PadV3Grad);
IMPL_OP_OPTILING(PadV3Grad).Tiling(Tiling4PadV3Grad).TilingParse<PadV3GradCompileInfo>(TilingPrepare4PadV3Grad);

} // namespace optiling
