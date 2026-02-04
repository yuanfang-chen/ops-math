/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "concat_v2_aicpu.h"

using namespace std;

namespace {
const char* const ConcatV2 = "ConcatV2";
}

namespace aicpu {
uint32_t ConcatV2CpuKernel::CheckConcatV2Params(const CpuKernelContext& ctx)
{
    AttrValue* n_ptr = ctx.GetAttr("N");
    OP_CHECK_IF((n_ptr == nullptr), OP_LOGE(ConcatV2, "Get attr N failed."), KERNEL_STATUS_PARAM_INVALID);
    n_ = n_ptr->GetInt();
    // "x" is a list of at least 1 "tensor" objects of the same type
    OP_CHECK_IF(!(n_ >= 1), OP_LOGE(ConcatV2, "Attr N must >= 1, but got attr N[%ld]", n_), KERNEL_STATUS_PARAM_INVALID);

    uint32_t input_num = ctx.GetInputsSize();

    // input_num is n_(concat tensor num) + 1(concat_dim)
    OP_CHECK_IF(!(static_cast<int64_t>(input_num) - 1 == n_),
        OP_LOGE(ConcatV2, "Input num must equal attr N[%ld + 1] but got input num[%u]", n_, input_num),
        KERNEL_STATUS_PARAM_INVALID);
    return KERNEL_STATUS_OK;
}

uint32_t ConcatV2CpuKernel::InitConcatV2Params(const CpuKernelContext& ctx)
{
    auto concat_dim_ptr = ctx.Input(static_cast<uint32_t>(n_));
    OP_CHECK_IF((concat_dim_ptr == nullptr), OP_LOGE(ConcatV2, "Get input concat_dim failed."), KERNEL_STATUS_PARAM_INVALID);
    auto concat_dim_shape_ptr = concat_dim_ptr->GetTensorShape();
    OP_CHECK_IF((concat_dim_shape_ptr == nullptr), OP_LOGE(ConcatV2, "Get input concat_dim shape failed."), KERNEL_STATUS_PARAM_INVALID);
    int32_t concat_dim_dims = concat_dim_shape_ptr->GetDims();
    OP_CHECK_IF(!((concat_dim_dims == 0) || ((concat_dim_dims == 1) && (concat_dim_shape_ptr->NumElements() == 1))),
        OP_LOGE(ConcatV2, "Input concat_dim should be a scalar integer, but got rank[%d].", concat_dim_dims),
        KERNEL_STATUS_PARAM_INVALID);
    int64_t concat_dim = 0;
    auto concat_dim_data_type = concat_dim_ptr->GetDataType();
    OP_CHECK_IF(!(concat_dim_data_type == DT_INT32 || concat_dim_data_type == DT_INT64),
        OP_LOGE(ConcatV2, "Input concat_dim data type must DT_INT32 or DT_INT64, but got data type[%d].", concat_dim_data_type),
        KERNEL_STATUS_PARAM_INVALID);
    auto concat_dim_data_ptr = concat_dim_ptr->GetData();
    OP_CHECK_IF((concat_dim_data_ptr == nullptr), OP_LOGE(ConcatV2, "Get input concat_dim data failed."), KERNEL_STATUS_PARAM_INVALID);

    if (concat_dim_data_type == DT_INT32) {
        int32_t temp_val = 0;
        OP_CHECK_IF(memcpy_s(&temp_val, sizeof(int32_t), concat_dim_data_ptr, sizeof(int32_t)) != EOK,
            OP_LOGE(ConcatV2, "memcpy concat_dim failed."), KERNEL_STATUS_PARAM_INVALID);
        concat_dim = static_cast<int64_t>(temp_val);
    } else if (concat_dim_data_type == DT_INT64) {
        OP_CHECK_IF(memcpy_s(&concat_dim, sizeof(int64_t), concat_dim_data_ptr, sizeof(int64_t)) != EOK,
            OP_LOGE(ConcatV2, "memcpy concat_dim failed."), KERNEL_STATUS_PARAM_INVALID);
    } else {
        OP_LOGE(ConcatV2, "Unsupported concat_dim data type: %d", concat_dim_data_type);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    auto input0_ptr = ctx.Input(0);
    OP_CHECK_IF((input0_ptr == nullptr), OP_LOGE(ConcatV2, "Get input x0 failed."), KERNEL_STATUS_PARAM_INVALID);
    auto input0_shape_ptr = input0_ptr->GetTensorShape();
    OP_CHECK_IF((input0_shape_ptr == nullptr), OP_LOGE(ConcatV2, "Get input x0 shape failed."), KERNEL_STATUS_PARAM_INVALID);
    input_dims_ = input0_shape_ptr->GetDims();
    data_type_ = input0_ptr->GetDataType();
    OP_LOGI(ConcatV2, "data type[%d]", data_type_);
    axis_ = concat_dim < 0 ? concat_dim + input_dims_ : concat_dim;
    OP_CHECK_IF(!(axis_ >= 0 && axis_ < input_dims_),
        OP_LOGE(ConcatV2, "Input concat_dim need in the range[%d, %d), but got %ld.", -input_dims_, input_dims_, concat_dim),
        KERNEL_STATUS_PARAM_INVALID);
    inputs_flat_dim0_ = 1;
    for (int32_t d = 0; d < axis_; ++d)
        inputs_flat_dim0_ *= input0_shape_ptr->GetDimSize(d);
    return KERNEL_STATUS_OK;
}

uint32_t ConcatV2CpuKernel::CheckAndInitParams(const CpuKernelContext& ctx)
{
    auto ret = this->CheckConcatV2Params(ctx);
    OP_CHECK_IF((ret != KERNEL_STATUS_OK), OP_LOGE(ConcatV2, "CheckConcatV2Params failed."),
        KERNEL_STATUS_PARAM_INVALID);
    ret = this->InitConcatV2Params(ctx);
    OP_CHECK_IF((ret != KERNEL_STATUS_OK), OP_LOGE(ConcatV2, "InitConcatV2Params failed."),
        KERNEL_STATUS_PARAM_INVALID);
    return KERNEL_STATUS_OK;
}

uint32_t ConcatV2CpuKernel::Compute(CpuKernelContext& ctx)
{
    OP_LOGI(ConcatV2, "ConcatV2CpuKernel start.");
    OP_CHECK_IF((CheckAndInitParams(ctx) != KERNEL_STATUS_OK),
        OP_LOGE(ConcatV2, "CheckAndInitParams failed."), KERNEL_STATUS_PARAM_INVALID);

    using ComputeFunc = uint32_t (ConcatV2CpuKernel::*)(CpuKernelContext&);
    static const std::unordered_map<DataType, ComputeFunc> calls_map = {
        {DT_FLOAT16, &ConcatV2CpuKernel::DoCompute<Eigen::half>},
        {DT_FLOAT, &ConcatV2CpuKernel::DoCompute<float>},
        {DT_INT8, &ConcatV2CpuKernel::DoCompute<int8_t>},
        {DT_INT16, &ConcatV2CpuKernel::DoCompute<int16_t>},
        {DT_INT32, &ConcatV2CpuKernel::DoCompute<int32_t>},
        {DT_INT64, &ConcatV2CpuKernel::DoCompute<int64_t>},
        {DT_UINT8, &ConcatV2CpuKernel::DoCompute<uint8_t>},
        {DT_UINT16, &ConcatV2CpuKernel::DoCompute<uint16_t>},
        {DT_UINT32, &ConcatV2CpuKernel::DoCompute<uint32_t>},
        {DT_UINT64, &ConcatV2CpuKernel::DoCompute<uint64_t>},
        {DT_BOOL, &ConcatV2CpuKernel::DoCompute<bool>},
        {DT_DOUBLE, &ConcatV2CpuKernel::DoCompute<double>},
        {DT_COMPLEX64, &ConcatV2CpuKernel::DoCompute<std::complex<float>>},
        {DT_COMPLEX128, &ConcatV2CpuKernel::DoCompute<std::complex<double>>},
        {DT_BFLOAT16, &ConcatV2CpuKernel::DoCompute<Eigen::bfloat16>},
    };

    auto iter = calls_map.find(data_type_);
    if (iter == calls_map.end()) {
        OP_LOGE(ConcatV2, "Unsupported datatype[%d]", data_type_);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    ComputeFunc fn = iter->second;
    return (this->*fn)(ctx);
}

REGISTER_CPU_KERNEL(ConcatV2, ConcatV2CpuKernel);
} // namespace aicpu