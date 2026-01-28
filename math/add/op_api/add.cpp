/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "add.h"
#include "op_api/aclnn_check.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_log.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(Add);

static const std::initializer_list<DataType> ASCEND910_AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_INT32, DataType::DT_BOOL,
    DataType::DT_INT8,  DataType::DT_UINT8,   DataType::DT_INT64};

static const std::initializer_list<DataType> ASCEND910B_AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_INT32, DataType::DT_INT8,     DataType::DT_UINT8,
    DataType::DT_INT64, DataType::DT_BF16,    DataType::DT_BOOL,  DataType::DT_COMPLEX64};

static const std::initializer_list<DataType> ASCEND610LITE_AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_INT32, DataType::DT_INT8, DataType::DT_UINT8};

static constexpr int64_t CACHE_LINE_SIZE = 128;
static constexpr int64_t DATA_SIZE_LIMIT = 8192 * 1024 * 64;
static constexpr int64_t DIM_TWO = 2;
static constexpr int64_t DIM_THREE = 3;
static constexpr int64_t DIM_FOUR = 4;

static inline const std::initializer_list<DataType>& GetAiCoreDtypeSupportListBySocVersion()
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_LOGI("curArch is %u", static_cast<uint32_t>(curArch));
    switch (curArch) {
        case NpuArch::DAV_2201:
        case NpuArch::DAV_3510: {
            return ASCEND910B_AICORE_DTYPE_SUPPORT_LIST;
        }
        case NpuArch::DAV_1001: {
            return ASCEND910_AICORE_DTYPE_SUPPORT_LIST;
        }
        case NpuArch::DAV_3102: {
            return ASCEND610LITE_AICORE_DTYPE_SUPPORT_LIST;
        }
        default: {
            return ASCEND910_AICORE_DTYPE_SUPPORT_LIST;
        }
    }
}

static bool isTensorContiguous(const op::Shape& viewShape, const op::Strides& strides)
{
    size_t shapeDim = viewShape.GetDimNum();
    size_t stridesDim = strides.size();
    if (shapeDim != stridesDim) {
        return false;
    }
    if (shapeDim == 0) {
        return true;
    }
    int64_t validStride = 1;
    for (int64_t i = shapeDim - 1; i >= 0; i--) {
        if (viewShape[i] == 1) {
            continue;
        }
        if (validStride != strides[i]) {
            return false;
        }
        validStride *= viewShape[i];
    }
    return true;
}

static bool isOnlyLastTwoAxesTransposed(const op::Shape& viewShape, const op::Strides& strides)
{
    size_t shapeDim = viewShape.GetDimNum();
    size_t stridesDim = strides.size();
    if (viewShape.GetDimNum() < DIM_TWO || shapeDim != stridesDim) {
        return false;
    }
    size_t lastDim = shapeDim - 1;
    size_t secondLastDim = stridesDim - DIM_TWO;
    bool transposedStride = (strides[lastDim] == viewShape[secondLastDim]) && (strides[secondLastDim] == 1);
    bool othersContiguous = true;
    if (shapeDim > 2) {
        int64_t expectedStride = viewShape[lastDim] * viewShape[secondLastDim];
        for (int64_t i = shapeDim - DIM_THREE; i >= 0; i--) {
            if (strides[i] != expectedStride) {
                othersContiguous = false;
                break;
            }
            expectedStride = expectedStride * viewShape[i];
        }
    }
    return transposedStride && othersContiguous;
}

static bool isBroadcastTemplateNonContiguousSupport(const aclTensor* input)
{
    auto viewShape = input->GetViewShape();
    auto viewStride = input->GetViewStrides();
    size_t shapeDim = viewShape.GetDimNum();
    size_t stridesDim = viewStride.size();
    size_t typeSize = op::TypeSize(input->GetDataType());
    int64_t cacheLineDim = CACHE_LINE_SIZE / typeSize;
    // 防御性校验
    if (shapeDim != stridesDim) {
        OP_LOGI("Broadcast Template NonContiguous UnSupported. shapeDim: %d stridesDim: %d", shapeDim, stridesDim);
        return false;
    }
    // dim > 4 不支持
    if (shapeDim > DIM_FOUR) {
        OP_LOGI("Broadcast Template NonContiguous UnSupported. shapeDim: %d > 4", shapeDim);
        return false;
    }
    if (!IsRegBase()) {
        OP_LOGI("Broadcast Template NonContiguous UnSupported. not RegBase");
        return false;
    }
    // 连续输入场景
    if (isTensorContiguous(viewShape, viewStride)) {
        OP_LOGI("Broadcast Template NonContiguous Supported. Tensor is Contiguous");
        return true;
    }
    // last轴128B连续场景
    if ((viewShape[shapeDim - 1] >= cacheLineDim) && (viewStride[stridesDim - 1] == 1)) {
        OP_LOGI(
            "Broadcast Template NonContiguous Supported. Shape[-1]: %d > %d and Stride[-1]: 1 Case",
            viewShape[shapeDim - 1], cacheLineDim);
        return true;
    }
    // -1轴stride != 1 只能单点取元素且stride > cacheLineDim
    if (viewStride[stridesDim - 1] > cacheLineDim) {
        OP_LOGI(
            "Broadcast Template NonContiguous Supported. Stride[-1]: %d > %d Case", viewStride[stridesDim - 1],
            cacheLineDim);
        return true;
    }
    // -1轴stride == 1且shape < cacheLineDim 且 -2轴stride > cacheLineDim
    if (stridesDim > 1 && viewStride[stridesDim - 1] == 1 && viewShape[shapeDim - 1] < cacheLineDim &&
        viewStride[stridesDim - DIM_TWO] > cacheLineDim) {
        OP_LOGI(
            "Broadcast Template NonContiguous Supported. Stride[-1]: 1 and Stride[-2] > %d and Shape[-1]: %d < %d Case",
            viewStride[stridesDim - DIM_TWO], viewShape[shapeDim - 1], cacheLineDim);
        return true;
    }
    // 尾轴小包的小shape场景
    if ((viewStride[stridesDim - 1] > 1 ||
         (viewStride[stridesDim - 1] == 1 && viewShape[shapeDim - 1] < cacheLineDim)) &&
        (viewShape.GetShapeSize() * typeSize < DATA_SIZE_LIMIT)) {
        OP_LOGI(
            "Broadcast Template NonContiguous Supported. Stride[-1]: %d Shape[-1]: %d and Tensor DataSize: %d < %d "
            "Case",
            viewStride[stridesDim - 1], viewShape[shapeDim - 1], viewShape.GetShapeSize() * typeSize, DATA_SIZE_LIMIT);
        return true;
    }
    // last轴转置场景
    if (isOnlyLastTwoAxesTransposed(viewShape, viewStride)) {
        OP_LOGI("BroadcastTemplateNonContiguousSupport is True, LastTwoAxesTransposed Case");
        return true;
    }

    return false;
}

// 根据芯片类型、dtype判断算子是否支持走aicore
static inline bool IsAiCoreSupport(const aclTensor* self)
{
    return CheckType(self->GetDataType(), GetAiCoreDtypeSupportListBySocVersion());
}

bool IsAddSupportNonContiguous(const aclTensor* self, const aclTensor* other)
{
    bool selfNonContiguousSupport = isBroadcastTemplateNonContiguousSupport(self);
    bool otherNonContiguousSupport = isBroadcastTemplateNonContiguousSupport(other);
    bool selfAiCoreSupport = IsAiCoreSupport(self);
    bool otherAiCoreSupport = IsAiCoreSupport(other);
    OP_LOGI(
        "IsAddSupportNonContiguous: selfNonContiguousSupport %d otherNonContiguousSupport %d selfAiCoreSupport %d "
        "otherAiCoreSupport %d",
        selfNonContiguousSupport, otherNonContiguousSupport, selfAiCoreSupport, otherAiCoreSupport);
    return selfNonContiguousSupport && otherNonContiguousSupport && selfAiCoreSupport && otherAiCoreSupport;
}

// AICORE算子kernel
static const aclTensor* AddAiCore(
    const aclTensor* self, const aclTensor* other, aclTensor* addOut, aclOpExecutor* executor)
{
    L0_DFX(AddAiCore, self, other, addOut);
    // 使用框架宏ADD_TO_LAUNCHER_LIST_AICORE，将AiCore Add算子加入任务队列
    // Add是算子的OpType，self、other是算子的输入，addOut是算子的输出
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Add, OP_INPUT(self, other), OP_OUTPUT(addOut));
    OP_CHECK(
        ret == ACL_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AddAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr);
    return addOut;
}

// AICPU算子kernel
static const aclTensor* AddAiCpu(
    const aclTensor* self, const aclTensor* other, aclTensor* addOut, aclOpExecutor* executor)
{
    // 使用框架宏ADD_TO_LAUNCHER_LIST_AICPU，将AiCpu Add算子加入任务队列
    // Add是算子的OpType，self、other是算子的输入，addOut是算子的输出
    L0_DFX(AddAiCpu, self, other);

    static internal::AicpuTaskSpace space("Add");
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(Add, OP_ATTR_NAMES(), OP_INPUT(self, other), OP_OUTPUT(addOut));
    OP_CHECK(
        ret == ACL_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AddAiCpu ADD_TO_LAUNCHER_LIST_AICPU failed."),
        return nullptr);
    return addOut;
}

const aclTensor* Add(const aclTensor* self, const aclTensor* other, aclOpExecutor* executor)
{
    Shape broadcastShape;
    if (!BroadcastInferShape(self->GetViewShape(), other->GetViewShape(), broadcastShape)) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "Broadcast %s and %s failed.", op::ToString(self->GetViewShape()).GetString(),
            op::ToString(other->GetViewShape()).GetString());
        return nullptr;
    }

    bool isMixDataType = (self->GetDataType() == DataType::DT_FLOAT16 && other->GetDataType() == DataType::DT_FLOAT) ||
                         (self->GetDataType() == DataType::DT_FLOAT && other->GetDataType() == DataType::DT_FLOAT16) ||
                         (self->GetDataType() == DataType::DT_BF16 && other->GetDataType() == DataType::DT_FLOAT) ||
                         (self->GetDataType() == DataType::DT_FLOAT && other->GetDataType() == DataType::DT_BF16);

    auto addOut = isMixDataType ? executor->AllocTensor(broadcastShape, DataType::DT_FLOAT) :
                                  executor->AllocTensor(broadcastShape, self->GetDataType());
    if (isMixDataType || (IsAiCoreSupport(self) && IsAiCoreSupport(other))) {
        return AddAiCore(self, other, addOut, executor);
    }

    return AddAiCpu(self, other, addOut, executor);
}

const aclTensor* AddInplace(const aclTensor* self, const aclTensor* other, aclOpExecutor* executor)
{
    Shape broadcastShape;
    if (!BroadcastInferShape(self->GetViewShape(), other->GetViewShape(), broadcastShape)) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "Broadcast %s and %s failed.", op::ToString(self->GetViewShape()).GetString(),
            op::ToString(other->GetViewShape()).GetString());
        return nullptr;
    }

    // 校验输出tensor的shape和other tensor一致
    if (broadcastShape != other->GetViewShape()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "self and other broadcastShape [%s] not equal to other shape [%s], do no support inplace from the 'other' tensor!", 
            op::ToString(broadcastShape).GetString(), op::ToString(other->GetViewShape()).GetString());
        return nullptr;
    }

    // 校验输出tensor的dtype和other tensor一致
    bool isMixDataType = (self->GetDataType() == DataType::DT_FLOAT16 && other->GetDataType() == DataType::DT_FLOAT) ||
                         (self->GetDataType() == DataType::DT_FLOAT && other->GetDataType() == DataType::DT_FLOAT16) ||
                         (self->GetDataType() == DataType::DT_BF16 && other->GetDataType() == DataType::DT_FLOAT) ||
                         (self->GetDataType() == DataType::DT_FLOAT && other->GetDataType() == DataType::DT_BF16);
    if (isMixDataType && (other->GetDataType() == DataType::DT_FLOAT16 || other->GetDataType() == DataType::DT_BF16)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "out dtype DataType::DT_FLOAT not equal to other dtype [%s], do no support inplace from the 'other' tensor!", 
            op::ToString(other->GetDataType()).GetString());
        return nullptr;
    }

    auto addOut = const_cast<aclTensor *>(other);

    if (isMixDataType || (IsAiCoreSupport(self) && IsAiCoreSupport(other))) {
        return AddAiCore(self, other, addOut, executor);
    }

    return AddAiCpu(self, other, addOut, executor);
}

} // namespace l0op
