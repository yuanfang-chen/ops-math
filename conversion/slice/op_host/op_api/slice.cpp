/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file slice.cpp
 * \brief
 */
#include "aclnn_kernels/slice.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(Slice);

// "float", "float16", "int8", "int16", "int32", "int64", "uint8", "uint16",
// "uint32", "uint64", "bool"
static const std::initializer_list<DataType> AICORE_DTYPE_SUPPORT_LIST_ASCEND910 = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_INT8,   DataType::DT_INT16,
    DataType::DT_INT32, DataType::DT_UINT8,   DataType::DT_UINT16, DataType::DT_UINT32,
    DataType::DT_INT64, DataType::DT_UINT64,  DataType::DT_BOOL};

// "float", "float16", "int8", "int16", "int32", "int64", "uint8", "uint16",
// "uint32", "uint64", "bool", "bfloat16"
static const std::initializer_list<DataType> AICORE_DTYPE_SUPPORT_LIST_ASCEND910B = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_INT8,   DataType::DT_INT16,
    DataType::DT_INT32, DataType::DT_UINT8,   DataType::DT_UINT16, DataType::DT_UINT32,
    DataType::DT_INT64, DataType::DT_UINT64,  DataType::DT_BOOL,   DataType::DT_BF16};

// "float", "float16", "int8", "int16", "int32", "int64", "uint8", "uint16",
// "uint32", "uint64", "bool", "bfloat16", "hifloat8", "float8_e5m2", "float8_e4m3fn"
static const std::initializer_list<DataType> AICORE_DTYPE_SUPPORT_LIST_ASCEND910D = {
    DataType::DT_FLOAT,    DataType::DT_FLOAT16,     DataType::DT_INT8,         DataType::DT_INT16,
    DataType::DT_INT32,    DataType::DT_UINT8,       DataType::DT_UINT16,       DataType::DT_UINT32,
    DataType::DT_INT64,    DataType::DT_UINT64,      DataType::DT_BOOL,         DataType::DT_BF16,
    DataType::DT_HIFLOAT8, DataType::DT_FLOAT8_E5M2, DataType::DT_FLOAT8_E4M3FN};

static bool IsAiCoreSupport(const aclTensor* self)
{
    if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B ||
        GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93) {
        return CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST_ASCEND910B);
    } else if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_95) {
        return CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST_ASCEND910D);
    }
    return CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST_ASCEND910);
}

const aclTensor* SliceAiCore(
    const aclTensor* x, const aclTensor* y, const aclTensor* offset, const aclTensor* size, aclOpExecutor* executor)
{
    L0_DFX(SliceAiCore, x, y, offset, size);
    ADD_TO_LAUNCHER_LIST_AICORE(Slice, OP_INPUT(x, offset, size), OP_OUTPUT(y));
    return y;
}

const aclTensor* SliceAiCpu(
    const aclTensor* x, const aclTensor* y, const aclTensor* offset, const aclTensor* size, aclOpExecutor* executor)
{
    L0_DFX(SliceAiCpu, x, y, offset, size);
    static internal::AicpuTaskSpace space("Slice", ge::DEPEND_CONST_VALUE, true);
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(
        Slice, OP_ATTR_NAMES({"T", "Index"}), OP_INPUT(x, offset, size), OP_OUTPUT(y),
        OP_ATTR(x->GetDataType(), size->GetDataType()));
    CHECK_RET(ret == ACLNN_SUCCESS, nullptr);
    return y;
}

const aclTensor* Slice(
    const aclTensor* x, const aclTensor* y, const aclTensor* offset, const aclTensor* size, aclOpExecutor* executor)
{
    if (IsAiCoreSupport(x)) {
        return SliceAiCore(x, y, offset, size, executor);
    }
    return SliceAiCpu(x, y, offset, size, executor);
}

const aclTensor* Slice(const aclTensor* x, const aclIntArray* offsets, const aclIntArray* size, aclOpExecutor* executor)
{
    auto out = executor->AllocTensor(x->GetDataType(), x->GetStorageFormat(), x->GetOriginalFormat());
    auto offsetTensor = executor->ConvertToTensor(offsets, ToOpDataType(ACL_INT64));
    auto sizeTensor = executor->ConvertToTensor(size, ToOpDataType(ACL_INT64));
    INFER_SHAPE(Slice, OP_INPUT(x, offsetTensor, sizeTensor), OP_OUTPUT(out), OP_EMPTY_ARG);
    return Slice(x, out, offsetTensor, sizeTensor, executor);
}

} // namespace l0op
