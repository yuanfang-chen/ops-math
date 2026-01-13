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
 * \file reduce_all_infershape.cpp
 * \brief ReduceAll 算子形状推导
 * 
 * 支持的场景：
 *   - dim = [-1]      → 沿最后一维归约
 *   - dim = [1]       → 沿第二维归约
 *   - dim = [1, 2]    → 沿中间两维归约
 *   - dim = [0, 2]    → 沿不连续的维度归约
 *   - dim = [0,1,2,3] → 全归约
 *   - dim = []        → dim 为空数组也是全归约
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {

// 属性索引（根据 reduce_all_def.cpp 中的定义顺序）
constexpr int32_t ATTR_INDEX_DIM = 0;
constexpr int32_t ATTR_INDEX_KEEPDIM = 1;

/**
 * @brief 计算归约后的输出形状（保留维度）
 */
static ge::graphStatus ReduceDimsWithKeepDims(
    const gert::Shape* inputShape,
    const std::vector<int64_t>& axes,
    gert::Shape* outputShape)
{
    int64_t dimNum = inputShape->GetDimNum();
    
    // 处理标量输入
    if (dimNum == 0) {
        outputShape->SetDimNum(0);
        return ge::GRAPH_SUCCESS;
    }
    
    // 复制输入形状
    *outputShape = *inputShape;
    
    // 将归约维度设为 1
    for (int64_t axis : axes) {
        int64_t normalizedAxis = axis < 0 ? axis + dimNum : axis;
        if (normalizedAxis >= 0 && normalizedAxis < dimNum) {
            outputShape->SetDim(normalizedAxis, 1);
        }
    }
    
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 计算归约后的输出形状（不保留维度）
 */
static ge::graphStatus ReduceDimsWithoutKeepDims(
    const gert::Shape* inputShape,
    const std::vector<int64_t>& axes,
    gert::Shape* outputShape)
{
    int64_t dimNum = inputShape->GetDimNum();
    
    // 处理标量输入
    if (dimNum == 0) {
        outputShape->SetDimNum(0);
        return ge::GRAPH_SUCCESS;
    }
    
    // 创建归约轴集合（归一化后的）
    std::set<int64_t> axisSet;
    for (int64_t axis : axes) {
        int64_t normalizedAxis = axis < 0 ? axis + dimNum : axis;
        if (normalizedAxis >= 0 && normalizedAxis < dimNum) {
            axisSet.insert(normalizedAxis);
        }
    }
    
    // 构建输出形状（跳过归约的维度）
    outputShape->SetDimNum(0);
    for (int64_t i = 0; i < dimNum; i++) {
        if (axisSet.find(i) == axisSet.end()) {
            outputShape->AppendDim(inputShape->GetDim(i));
        }
    }
    
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief ReduceAll 形状推导主函数
 */
static ge::graphStatus InferShape4ReduceAll(gert::InferShapeContext* context)
{
    OP_LOGI("ReduceAll", "Begin InferShape4ReduceAll.");
    
    // 获取输入形状
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    
    // 获取输出形状指针
    auto outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    
    // 获取属性
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    
    // 获取 dim 属性（索引 0）
    auto dimAttr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_INDEX_DIM);
    OP_CHECK_NULL_WITH_CONTEXT(context, dimAttr);
    
    // 获取 keepdim 属性（索引 1）
    const bool* keepdimPtr = attrs->GetAttrPointer<bool>(ATTR_INDEX_KEEPDIM);
    bool keepdim = keepdimPtr ? *keepdimPtr : false;
    
    int64_t inputDimNum = inputShape->GetDimNum();
    int64_t axesSize = dimAttr->GetSize();
    
    // 构建归约轴列表
    std::vector<int64_t> axes;
    
    if (axesSize == 0) {
        // dim = [] 表示全归约，对所有维度进行归约
        OP_LOGI("ReduceAll", "dim is empty, performing full reduction on all %ld dimensions.", inputDimNum);
        axes.resize(inputDimNum);
        for (int64_t i = 0; i < inputDimNum; i++) {
            axes[i] = i;
        }
    } else {
        // 从属性中读取指定的轴
        const int64_t* axesData = static_cast<const int64_t*>(dimAttr->GetData());
        axes.assign(axesData, axesData + axesSize);
        OP_LOGI("ReduceAll", "Reducing along %ld specified axes.", axesSize);
    }
    
    // 根据 keepdim 计算输出形状
    ge::graphStatus ret;
    if (keepdim) {
        ret = ReduceDimsWithKeepDims(inputShape, axes, outputShape);
    } else {
        ret = ReduceDimsWithoutKeepDims(inputShape, axes, outputShape);
    }
    
    OP_LOGI("ReduceAll", "Output shape has %zu dimensions.", outputShape->GetDimNum());
    
    return ret;
}

/**
 * @brief ReduceAll 数据类型推导
 */
static ge::graphStatus InferDataType4ReduceAll(gert::InferDataTypeContext* context)
{
    OP_LOGI("ReduceAll", "Begin InferDataType4ReduceAll.");
    
    // 输出数据类型与输入相同（都是 int8）
    const ge::DataType inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    
    return ge::GRAPH_SUCCESS;
}

// 注册 InferShape 实现
IMPL_OP_INFERSHAPE(ReduceAll)
    .InferShape(InferShape4ReduceAll)
    .InferDataType(InferDataType4ReduceAll);

} // namespace ops
