/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <vector>
#include <iostream>

#include "aclnn_nan_sum.h"
#include "nan_sum.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/tensor_view_utils.h"
#include "op_api/aclnn_check.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> ASCEND910_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT};

static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT};

static bool CheckNotNull(const aclTensor* self, const aclIntArray* dims, const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(dims, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* self, const aclTensor* out)
{
    bool isAscend910BSocVersion =
        (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B ||
         GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93 || IsRegBase());
    const std::initializer_list<op::DataType> CURRENT_DTYPE_SUPPORT_LIST =
        isAscend910BSocVersion ? ASCEND910B_DTYPE_SUPPORT_LIST : ASCEND910_DTYPE_SUPPORT_LIST;

    OP_CHECK_DTYPE_NOT_SUPPORT(self, CURRENT_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(out, CURRENT_DTYPE_SUPPORT_LIST, return false);
    return true;
}

static bool CheckShapeValid(const aclTensor* self)
{
    auto inputShape = self->GetViewShape();

    if (inputShape.GetDimNum() == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "input tensor shape is invalid.");
        return false;
    }

    return true;
}

static bool CheckAttr(const aclIntArray* dims)
{
    if (dims == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "dims is null pointer.");
        return false;
    }
    return true;
}

// 标准化 dim 参数（处理负数）
static void NormalizeDims(const aclIntArray* dims, int64_t dimNum, std::vector<int64_t>& normalizedDims)
{
    normalizedDims.clear();
    auto dimsSize = dims->Size();
    OP_LOGI("aclnn", "NormalizeDims: dimsSize=%lu, dimNum=%ld", dimsSize, dimNum);
    for (uint64_t i = 0; i < dimsSize; ++i) {
        int64_t dim = (*dims)[i];
        OP_LOGI("aclnn", "NormalizeDims: original dim[%lu]=%ld", i, dim);
        if (dim < 0) {
            dim += dimNum;
        }
        normalizedDims.push_back(dim);
        OP_LOGI("aclnn", "NormalizeDims: normalized dim[%lu]=%ld", i, dim);
    }
    
    // 从大到小排序（为了从后向前归约）
    std::sort(normalizedDims.begin(), normalizedDims.end(), std::greater<int64_t>());
}

// 计算单轴归约的输出 shape
static void ComputeSingleAxisOutputShape(
    const std::vector<int64_t>& inputShape,
    int64_t axis,
    bool keepDims,
    std::vector<int64_t>& outputShape)
{
    outputShape = inputShape;
    if (keepDims) {
        outputShape[axis] = 1;
    } else {
        outputShape.erase(outputShape.begin() + axis);
    }
}

static aclnnStatus GetWorkspaceSize(const aclTensor* self, const aclIntArray* dims, bool keepDims,
                                     aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    std::cout << "[aclnn] GetWorkspaceSize: entered" << std::endl;
    std::cout << "[aclnn] GetWorkspaceSize: self=" << self << ", dims=" << dims 
              << ", keepDims=" << keepDims << ", out=" << out << std::endl;
    
    if (!CheckNotNull(self, dims, out)) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!CheckAttr(dims)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckDtypeValid(self, out)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckShapeValid(self)) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto inShape = self->GetViewShape();
    int64_t dimNum = inShape.GetDimNum();
    std::cout << "[aclnn] GetWorkspaceSize: input shape dimNum=" << dimNum << std::endl;
    
    // 打印输入shape
    std::cout << "[aclnn] GetWorkspaceSize: input shape = [";
    for (int64_t i = 0; i < dimNum; i++) {
        std::cout << inShape.GetDim(i);
        if (i < dimNum - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    
    // 标准化 dims 参数（处理负数并排序）
    std::vector<int64_t> normalizedDims;
    NormalizeDims(dims, dimNum, normalizedDims);
    std::cout << "[aclnn] GetWorkspaceSize: normalizedDims size=" << normalizedDims.size() << std::endl;
    
    uint8_t dimsCount = static_cast<uint8_t>(normalizedDims.size());
    
    // 计算输出 shape
    std::vector<int64_t> outputShapeVec;
    std::vector<int64_t> inShapeVec;
    for (int64_t i = 0; i < dimNum; ++i) {
        inShapeVec.push_back(inShape.GetDim(i));
    }
    
    if (dimsCount == 1) {
        // 单轴归约：直接计算输出 shape
        ComputeSingleAxisOutputShape(inShapeVec, normalizedDims[0], keepDims, outputShapeVec);
    } else {
        // 多轴归约：使用多轮归约的方式计算最终输出 shape
        std::vector<int64_t> currentShape = inShapeVec;
        for (int64_t i = 0; i < static_cast<int64_t>(dimsCount); ++i) {
            // 每次归约使用原始轴（排序后的）
            int64_t axis = normalizedDims[i];
            // 调整 axis（因为每轮归约后 shape 会变化）
            if (axis >= static_cast<int64_t>(currentShape.size())) {
                axis = currentShape.size() - 1;
            }
            ComputeSingleAxisOutputShape(currentShape, axis, false, currentShape);
        }
        
        // 如果 keepDims，在最终输出中插入 1
        if (keepDims) {
            outputShapeVec = inShapeVec;
            for (size_t i = 0; i < normalizedDims.size(); ++i) {
                int64_t dimIndex = normalizedDims[i];
                if (dimIndex >= 0 && dimIndex < static_cast<int64_t>(outputShapeVec.size())) {
                    outputShapeVec[dimIndex] = 1;
                }
            }
        } else {
            outputShapeVec = currentShape;
        }
    }

    std::cout << "[aclnn] GetWorkspaceSize: output shape = [";
    for (size_t i = 0; i < outputShapeVec.size(); i++) {
        std::cout << outputShapeVec[i];
        if (i < outputShapeVec.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    // 设置输出 shape
    auto outShape = out->GetViewShape();
    for (int64_t i = 0; i < static_cast<int64_t>(outputShapeVec.size()); ++i) {
        outShape.SetDim(i, outputShapeVec[i]);
    }

    // 创建 axes tensor - 注意：def文件中dims定义为DT_INT32
    auto axes = uniqueExecutor->ConvertToTensor(normalizedDims.data(), normalizedDims.size(), op::DataType::DT_INT32);
    CHECK_RET(axes != nullptr, ACLNN_ERR_INNER_NULLPTR);

    std::cout << "[aclnn] GetWorkspaceSize: calling l0op::NanSum..." << std::endl;
    
    // 调用 NanSum 算子执行计算 - 传递 axes tensor
    auto result = l0op::NanSum(self, dims, axes, keepDims, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER);

    std::cout << "[aclnn] GetWorkspaceSize: l0op::NanSum returned" << std::endl;

    // 获取计算过程中需要使用的 workspace 大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    std::cout << "[aclnn] GetWorkspaceSize: workspaceSize=" << *workspaceSize << std::endl;
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnNanSumGetWorkspaceSize(
    const aclTensor* self, const aclIntArray* dims, bool keepDims, aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    auto ret = GetWorkspaceSize(self, dims, keepDims, out, workspaceSize, executor);
    return ret;
}

aclnnStatus aclnnNanSum(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
