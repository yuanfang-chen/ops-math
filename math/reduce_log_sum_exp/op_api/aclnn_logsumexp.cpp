/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_logsumexp.h"

#include <cmath>
#include <cstdint>
#include <vector>

#include "reduce_logsumexp.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transdata.h"
#include "conversion/fill/op_api/fill.h"
#include "op_api/aclnn_check.h"
#include "op_api/op_api_def.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace {
static const std::initializer_list<DataType> kInputDtypeSupportList = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16};
static const std::initializer_list<DataType> kOutputDtypeSupportList = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16};

static bool CheckNotNull(const aclTensor* self, const aclIntArray* dim, const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(dim, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool NormalizeAxes(const aclTensor* self, const aclIntArray* dim, std::vector<int64_t>& normalizedAxes)
{
    normalizedAxes.clear();
    const int64_t rank = static_cast<int64_t>(self->GetViewShape().GetDimNum());
    if (rank == 0) {
        if (dim->Size() != 0) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Scalar input only supports empty dim.");
            return false;
        }
        return true;
    }

    if (dim->Size() == 0) {
        normalizedAxes.reserve(static_cast<size_t>(rank));
        for (int64_t axis = 0; axis < rank; ++axis) {
            normalizedAxes.push_back(axis);
        }
        return true;
    }

    std::vector<uint8_t> seen(static_cast<size_t>(rank), 0U);
    normalizedAxes.reserve(dim->Size());
    for (size_t i = 0; i < dim->Size(); ++i) {
        int64_t axis = (*dim)[i];
        if (axis < 0) {
            axis += rank;
        }
        if (axis < 0 || axis >= rank) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Dim %ld out of range for rank %ld.", (*dim)[i], rank);
            return false;
        }
        if (seen[static_cast<size_t>(axis)] != 0U) {
            continue;
        }
        seen[static_cast<size_t>(axis)] = 1U;
        normalizedAxes.push_back(axis);
    }
    return true;
}

static bool CheckDtypeValid(const aclTensor* self, const aclTensor* out)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(self, kInputDtypeSupportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(out, kOutputDtypeSupportList, return false);
    if (self->GetDataType() != out->GetDataType()) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Input dtype [%s] and output dtype [%s] must be identical.",
            ToString(self->GetDataType()).GetString(),
            ToString(out->GetDataType()).GetString());
        return false;
    }
    return true;
}

static bool CheckFormatValid(const aclTensor* self, const aclTensor* out)
{
    if (self->GetStorageFormat() != Format::FORMAT_ND || out->GetStorageFormat() != Format::FORMAT_ND) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ReduceLogSumExp currently only supports ND format.");
        return false;
    }
    return true;
}

static void BuildExpectedShape(
    const Shape& inputShape,
    const std::vector<int64_t>& normalizedAxes,
    bool keepDim,
    Shape& expectedShape)
{
    expectedShape.SetDimNum(0U);
    const size_t rank = inputShape.GetDimNum();
    if (rank == 0U) {
        return;
    }

    std::vector<uint8_t> reduced(rank, 0U);
    for (int64_t axis : normalizedAxes) {
        reduced[static_cast<size_t>(axis)] = 1U;
    }

    if (keepDim) {
        expectedShape.SetDimNum(rank);
        for (size_t axis = 0; axis < rank; ++axis) {
            const int64_t dimValue = (reduced[axis] != 0U) ? 1 : inputShape.GetDim(axis);
            expectedShape.SetDim(axis, dimValue);
        }
        return;
    }

    if (normalizedAxes.size() == rank) {
        return;
    }

    for (size_t axis = 0; axis < rank; ++axis) {
        if (reduced[axis] == 0U) {
            expectedShape.AppendDim(inputShape.GetDim(axis));
        }
    }
}

static bool CheckShapeValid(const aclTensor* self, const aclIntArray* dim, bool keepDim, const aclTensor* out)
{
    std::vector<int64_t> normalizedAxes;
    if (!NormalizeAxes(self, dim, normalizedAxes)) {
        return false;
    }

    Shape expectedShape;
    BuildExpectedShape(self->GetViewShape(), normalizedAxes, keepDim, expectedShape);
    if (expectedShape == out->GetViewShape()) {
        return true;
    }

    OP_LOGE(
        ACLNN_ERR_PARAM_INVALID,
        "Expect out shape [%s], but got [%s].",
        ToString(expectedShape).GetString(),
        ToString(out->GetViewShape()).GetString());
    return false;
}

static aclnnStatus CheckParams(const aclTensor* self, const aclIntArray* dim, bool keepDim, const aclTensor* out)
{
    CHECK_RET(CheckNotNull(self, dim, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(self, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormatValid(self, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapeValid(self, dim, keepDim, out), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus FillOutputWithNegInf(aclTensor* out, aclOpExecutor* executor)
{
    if (out->IsEmpty()) {
        return ACLNN_SUCCESS;
    }

    auto outputDims = ToShapeVector(out->GetViewShape());
    auto shapeArray = executor->AllocIntArray(outputDims.data(), outputDims.size());
    CHECK_RET(shapeArray != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto dimsTensor = executor->ConvertToTensor(shapeArray, DataType::DT_INT64);
    CHECK_RET(dimsTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    aclScalar* scalar = executor->AllocScalar(-INFINITY);
    CHECK_RET(scalar != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto valueTensor = executor->ConvertToTensor(scalar, out->GetDataType());
    CHECK_RET(valueTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto fillTensor = l0op::Fill(dimsTensor, valueTensor, shapeArray, executor);
    CHECK_RET(fillTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResult = l0op::ViewCopy(fillTensor, out, executor);
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}
}  // namespace

aclnnStatus aclnnLogSumExpGetWorkspaceSize(
    const aclTensor* self,
    const aclIntArray* dim,
    bool keepDim,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnLogSumExp, DFX_IN(self, dim, keepDim), DFX_OUT(out));

    auto ret = CheckParams(self, dim, keepDim, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    if (self->IsEmpty()) {
        ret = FillOutputWithNegInf(out, uniqueExecutor.get());
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto result = l0op::ReduceLogSumExp(selfContiguous, dim, keepDim, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(CheckShapeAndScalarSame(result, out), ACLNN_ERR_PARAM_INVALID);

    auto viewCopyResult = l0op::ViewCopy(result, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnLogSumExp(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnLogSumExp);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
