/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_uniform.h"
#include "random/stateless_random_uniform_v2/op_api/stateless_random_uniform_v2.h"
#include "dsa_random_uniform.h"
#include "aclnn_kernels/cast.h"
#include "math/muls/op_api/muls.h"
#include "math/add/op_api/add.h"
#include "../../../../conversion/concat_d/op_api/concat_d.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/op_api_def.h"
#include "opdev/platform.h"
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/shape_utils.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "math/ones_like/op_api/ones_like.h"
#include "math/zero_op/op_api/zero_op.h"
#include "math/equal/op_api/equal.h"
#include "conversion/fill/op_api/fill.h"
#include "math/select/op_api/select.h"
#include "math/sub/op_api/sub.h"
#include "math/mul/op_api/mul.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT,   op::DataType::DT_INT32,  op::DataType::DT_INT64,
    op::DataType::DT_FLOAT16, op::DataType::DT_INT16,  op::DataType::DT_INT8,
    op::DataType::DT_UINT8,   op::DataType::DT_DOUBLE, op::DataType::DT_BF16};

static bool CheckNotNull(const aclTensor* self)
{
    OP_CHECK_NULL(self, return false);
    return true;
}

inline static bool CheckSocVersionIsSupportBf16(void)
{
    return GetCurrentPlatformInfo().GetSocVersion() >= SocVersion::ASCEND910B &&
           GetCurrentPlatformInfo().GetSocVersion() <= SocVersion::ASCEND910E;
}

static inline bool CheckSocVersionIsSupportDSA(void)
{
    return GetCurrentPlatformInfo().GetSocVersion() >= SocVersion::ASCEND910B &&
           GetCurrentPlatformInfo().GetSocVersion() <= SocVersion::ASCEND910E;
}

static bool CheckDtypeValid(const aclTensor* self)
{
    // 如果soc是310系列芯片，则不支持DT_BF16，需要校验拦截
    if (!CheckSocVersionIsSupportBf16() && (self->GetDataType() == op::DataType::DT_BF16)) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Input dtype of aclnnInplaceUniform is not support bfloat16 in current socversion.");
        return false;
    }

    // 检查self的数据类型是否在Uniform算子的支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(self, DTYPE_SUPPORT_LIST, return false);
    return true;
}

static bool CheckShape(const aclTensor* self)
{
    OP_CHECK_MAX_DIM(self, MAX_SUPPORT_DIMS_NUMS, return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* self, double from, double to)
{
    CHECK_RET(CheckNotNull(self), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(self), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(self), ACLNN_ERR_PARAM_INVALID);
    if (from > to) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "from cannot be greater than to, from is %lf and to is %lf.", from, to);
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclScalar* CreateScalar(float input, op::DataType dtype, aclOpExecutor* executor)
{
    op::fp16_t ratioF16;
    op::bfloat16 ratioBf16;
    OP_LOGI("input %f dtype %d", input, dtype);
    switch (dtype) {
        case op::DataType::DT_FLOAT16:
            ratioF16 = input;
            return executor->AllocScalar(&ratioF16.val, op::DataType::DT_FLOAT16);
        case op::DataType::DT_BF16:
            ratioBf16 = input;
            return executor->AllocScalar(&ratioBf16.value, op::DataType::DT_BF16);
        default:
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "invalid dtype, must be bfloat16 or float16.");
            return nullptr;
    }
}

static aclTensor* ProcessOffsetTensor(const aclTensor* offsetTensor, int64_t offset, aclOpExecutor* executor)
{
    FVector<int64_t> tmpVector = {static_cast<int64_t>(offset)};
    auto offsetTmpTensor = executor->ConvertToTensor(tmpVector.data(), tmpVector.size(), offsetTensor->GetDataType());
    CHECK_RET(offsetTmpTensor != nullptr, nullptr);
    auto offsetAddOut = l0op::Add(offsetTensor, offsetTmpTensor, executor);
    CHECK_RET(offsetAddOut != nullptr, nullptr);
    // concat
    FVector<int64_t> zeroVector = {static_cast<int64_t>(0)};
    auto zeroTensor = executor->ConvertToTensor(zeroVector.data(), zeroVector.size(), offsetTensor->GetDataType());
    CHECK_RET(zeroTensor != nullptr, nullptr);
    FVector<const aclTensor*> tensorListOnce;
    tensorListOnce.emplace_back(zeroTensor);
    tensorListOnce.emplace_back(offsetAddOut);
    auto tensorList = executor->AllocTensorList(tensorListOnce.data(), tensorListOnce.size());
    auto concatTensor = l0op::ConcatD(tensorList, 0, executor);
    CHECK_RET(concatTensor != nullptr, nullptr);

    return concatTensor;
}

aclnnStatus aclnnInplaceUniformGetWorkspaceSize(
    const aclTensor* selfRef, double from, double to, uint64_t seed, uint64_t offset, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnInplaceUniform, DFX_IN(selfRef, from, to, seed, offset), DFX_OUT(selfRef));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(selfRef, from, to);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (selfRef->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    const aclTensor* computeOut = nullptr;
    if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B ||
        GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93) {
        auto inputShape = op::ToShapeVector(selfRef->GetViewShape());
        auto inputShapeArray = uniqueExecutor.get()->AllocIntArray(inputShape.data(), inputShape.size());
        CHECK_RET(inputShapeArray != nullptr, ACLNN_ERR_INNER_NULLPTR);
        op::DataType dtype = selfRef->GetDataType();
        aclScalar* fromScalar = nullptr;
        aclScalar* toScalar = nullptr;
        fromScalar = uniqueExecutor.get()->AllocScalar(static_cast<float>(from));
        toScalar = uniqueExecutor.get()->AllocScalar(static_cast<float>(to));
        CHECK_RET(fromScalar != nullptr, ACLNN_ERR_INNER_NULLPTR);
        CHECK_RET(toScalar != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto zeroScalar = uniqueExecutor.get()->AllocScalar(static_cast<float>(0.0f));
        auto oneScalar = uniqueExecutor.get()->AllocScalar(static_cast<float>(1.0f));
        CHECK_RET(zeroScalar != nullptr, ACLNN_ERR_INNER_NULLPTR);
        CHECK_RET(oneScalar != nullptr, ACLNN_ERR_INNER_NULLPTR);

        if (dtype == op::DataType::DT_FLOAT16 || dtype == op::DataType::DT_BF16) {
            auto uniformOut = l0op::DSARandomUniform(inputShapeArray, seed, offset, zeroScalar, oneScalar, uniqueExecutor.get());
            CHECK_RET(uniformOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

            // 生成to、from tensor
            const aclTensor* dims = nullptr;
            if (selfRef->GetViewShape().GetDimNum() != 0) {
                dims = uniqueExecutor.get()->ConvertToTensor(inputShape.data(), inputShape.size(), op::ToOpDataType(ACL_INT64));
            } else {
                FVector<int64_t> tmp;
                tmp.push_back(1);
                dims = uniqueExecutor.get()->ConvertToTensor(tmp.data(), tmp.size(), op::ToOpDataType(ACL_INT64));
                inputShapeArray = uniqueExecutor.get()->AllocIntArray(tmp.data(), tmp.size());
            }
            CHECK_RET(dims != nullptr, ACLNN_ERR_INNER_NULLPTR);
            CHECK_RET(inputShapeArray != nullptr, ACLNN_ERR_INNER_NULLPTR);
            const aclTensor* fromTmpTensor = uniqueExecutor.get()->ConvertToTensor(fromScalar, dtype);
            CHECK_RET(fromTmpTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
            const aclTensor* toTmpTensor = uniqueExecutor.get()->ConvertToTensor(toScalar, dtype);
            CHECK_RET(toTmpTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto fromTensor = l0op::Fill(dims, fromTmpTensor, inputShapeArray, uniqueExecutor.get());
            CHECK_RET(fromTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto toTensor = l0op::Fill(dims, toTmpTensor, inputShapeArray, uniqueExecutor.get());
            CHECK_RET(toTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto rangeTensor = l0op::Sub(toTensor, fromTensor, uniqueExecutor.get());
            CHECK_RET(rangeTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto rangeFP32Tensor = l0op::Cast(rangeTensor, op::DataType::DT_FLOAT, uniqueExecutor.get());
            CHECK_RET(rangeFP32Tensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
            // auto value = static_cast<scalar_t>(rand * range + from); rand、range为opmath_t，from为scalar_t
            auto mulsOut = l0op::Mul(uniformOut, rangeFP32Tensor, uniqueExecutor.get());
            CHECK_RET(mulsOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

            auto fromFP32Tensor = l0op::Cast(fromTmpTensor, mulsOut->GetDataType(), uniqueExecutor.get());
            CHECK_RET(fromFP32Tensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto addOut = l0op::Add(mulsOut, fromFP32Tensor, uniqueExecutor.get());
            CHECK_RET(addOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

            auto uniformCastOut = l0op::Cast(addOut, dtype, uniqueExecutor.get());
            CHECK_RET(uniformCastOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

            // 将生成的随机数结果中的to转为from (auto reverse_bound_value = value == to ? from : value;)
            auto equalResult = l0op::Equal(uniformCastOut, toTensor, uniqueExecutor.get());
            CHECK_RET(equalResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
            computeOut = l0op::SelectV2(equalResult, fromTensor, uniformCastOut, uniqueExecutor.get());
            CHECK_RET(computeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        } else {
            computeOut = l0op::DSARandomUniform(inputShapeArray, seed, offset, fromScalar, toScalar, uniqueExecutor.get());
            CHECK_RET(computeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    } else {
        int32_t alg = 1;
        auto uniformOut = l0op::StatelessRandomUniformV2(selfRef, seed, offset, alg, uniqueExecutor.get());
        CHECK_RET(uniformOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto mulsOut = l0op::Muls(uniformOut, to - from, uniqueExecutor.get());
        CHECK_RET(mulsOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto fromTensor = uniqueExecutor.get()->ConvertToTensor(&from, 1, mulsOut->GetDataType());
        computeOut = l0op::Add(mulsOut, fromTensor, uniqueExecutor.get());
    }
    CHECK_RET(computeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto castOut = l0op::Cast(computeOut, selfRef->GetDataType(), uniqueExecutor.get());
    CHECK_RET(castOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(castOut, selfRef, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnInplaceUniformTensorGetWorkspaceSize(
    const aclTensor* selfRef, double from, double to, const aclTensor* seedTensor, const aclTensor* offsetTensor,
    uint64_t offset, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(
        aclnnInplaceUniformTensor, DFX_IN(selfRef, from, to, seedTensor, offsetTensor, offset), DFX_OUT(selfRef));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    CHECK_RET(CheckSocVersionIsSupportDSA(), ACLNN_ERR_PARAM_INVALID);
    auto ret = CheckParams(selfRef, from, to);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (selfRef->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    const aclTensor* computeOut = nullptr;
    auto inputShape = op::ToShapeVector(selfRef->GetViewShape());
    auto inputShapeArray = uniqueExecutor.get()->AllocIntArray(inputShape.data(), inputShape.size());
    CHECK_RET(inputShapeArray != nullptr, ACLNN_ERR_INNER_NULLPTR);
    op::DataType dtype = selfRef->GetDataType();
    aclScalar* fromScalar = nullptr;
    aclScalar* toScalar = nullptr;
    if (dtype == op::DataType::DT_FLOAT16 || dtype == op::DataType::DT_BF16) {
        fromScalar = CreateScalar(static_cast<float>(from), selfRef->GetDataType(), uniqueExecutor.get());
        toScalar = CreateScalar(static_cast<float>(to), selfRef->GetDataType(), uniqueExecutor.get());
    } else {
        fromScalar = uniqueExecutor.get()->AllocScalar(static_cast<float>(from));
        toScalar = uniqueExecutor.get()->AllocScalar(static_cast<float>(to));
    }
    CHECK_RET(fromScalar != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(toScalar != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto concatTensor = ProcessOffsetTensor(offsetTensor, offset, uniqueExecutor.get());
    CHECK_RET(concatTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
    computeOut = l0op::DSARandomUniformTensor(
        inputShapeArray, seedTensor, concatTensor, fromScalar, toScalar, uniqueExecutor.get());
    CHECK_RET(computeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto castOut = l0op::Cast(computeOut, selfRef->GetDataType(), uniqueExecutor.get());
    CHECK_RET(castOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(castOut, selfRef, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnInplaceUniform(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInplaceUniform);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnInplaceUniformTensor(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInplaceUniformTensor);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
