/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_adam_apply_one.h"
#include "adam_apply_one.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/cast.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16
};

static bool CheckNotNull(const aclTensor* input0, const aclTensor* input1, const aclTensor* input2,
                     const aclTensor* input3, const aclTensor* input4, const aclTensor* mul0_x,
                     const aclTensor* mul1_x, const aclTensor* mul2_x, const aclTensor* mul3_x,
                     const aclTensor* add2_y, aclTensor* output0, aclTensor* output1,
                     aclTensor* output2)
{
    OP_CHECK_NULL(input0, return false);
    OP_CHECK_NULL(input1, return false);
    OP_CHECK_NULL(input2, return false);
    OP_CHECK_NULL(input3, return false);
    OP_CHECK_NULL(input4, return false);
    OP_CHECK_NULL(mul0_x, return false);
    OP_CHECK_NULL(mul1_x, return false);
    OP_CHECK_NULL(mul2_x, return false);
    OP_CHECK_NULL(mul3_x, return false);
    OP_CHECK_NULL(add2_y, return false);
    OP_CHECK_NULL(output0, return false);
    OP_CHECK_NULL(output1, return false);
    OP_CHECK_NULL(output2, return false);
    return true;
}

static inline bool CheckSocVersionIsSupportBf16(void)
{
    return GetCurrentPlatformInfo().GetSocVersion() >= SocVersion::ASCEND910B &&
           GetCurrentPlatformInfo().GetSocVersion() <= SocVersion::ASCEND910E;
}

static bool CheckDtypeValid(const aclTensor* input0, const aclTensor* input1, const aclTensor* input2,
                         const aclTensor* input3, const aclTensor* input4, const aclTensor* mul0_x,
                         const aclTensor* mul1_x, const aclTensor* mul2_x, const aclTensor* mul3_x,
                         const aclTensor* add2_y, aclTensor* output0, aclTensor* output1,
                         aclTensor* output2)
{
    if (!CheckSocVersionIsSupportBf16() && (input0->GetDataType() == op::DataType::DT_BF16)) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Input dtype of aclnnAdamApplyOne is not support bfloat16 in current socversion.");
        return false;
    }

    OP_CHECK_DTYPE_NOT_SUPPORT(input0, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(input1, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(input2, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(input3, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(input4, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(mul0_x, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(mul1_x, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(mul2_x, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(mul3_x, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(add2_y, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(output0, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(output1, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(output2, DTYPE_SUPPORT_LIST, return false);

    OP_CHECK_DTYPE_NOT_SAME(input0, input1, return false);
    OP_CHECK_DTYPE_NOT_SAME(input0, input2, return false);
    OP_CHECK_DTYPE_NOT_SAME(input0, input3, return false);
    OP_CHECK_DTYPE_NOT_SAME(input0, input4, return false);
    OP_CHECK_DTYPE_NOT_SAME(input0, mul0_x, return false);
    OP_CHECK_DTYPE_NOT_SAME(input0, mul1_x, return false);
    OP_CHECK_DTYPE_NOT_SAME(input0, mul2_x, return false);
    OP_CHECK_DTYPE_NOT_SAME(input0, mul3_x, return false);
    OP_CHECK_DTYPE_NOT_SAME(input0, add2_y, return false);
    OP_CHECK_DTYPE_NOT_SAME(input0, output0, return false);
    OP_CHECK_DTYPE_NOT_SAME(input0, output1, return false);
    OP_CHECK_DTYPE_NOT_SAME(input0, output2, return false);

    return true;
}

static bool CheckShape(const aclTensor* input0, const aclTensor* input1, const aclTensor* input2,
                    const aclTensor* input3, const aclTensor* input4, const aclTensor* mul0_x,
                    const aclTensor* mul1_x, const aclTensor* mul2_x, const aclTensor* mul3_x,
                    const aclTensor* add2_y, aclTensor* output0, aclTensor* output1,
                    aclTensor* output2)
{
    const int MAX_DIM = 8;
    OP_CHECK_MAX_DIM(input0, MAX_DIM, return false);
    OP_CHECK_MAX_DIM(input1, MAX_DIM, return false);
    OP_CHECK_MAX_DIM(input2, MAX_DIM, return false);
    OP_CHECK_MAX_DIM(input3, MAX_DIM, return false);
    OP_CHECK_MAX_DIM(input4, MAX_DIM, return false);
    OP_CHECK_MAX_DIM(mul0_x, MAX_DIM, return false);
    OP_CHECK_MAX_DIM(mul1_x, MAX_DIM, return false);
    OP_CHECK_MAX_DIM(mul2_x, MAX_DIM, return false);
    OP_CHECK_MAX_DIM(mul3_x, MAX_DIM, return false);
    OP_CHECK_MAX_DIM(add2_y, MAX_DIM, return false);
    OP_CHECK_MAX_DIM(output0, MAX_DIM, return false);
    OP_CHECK_MAX_DIM(output1, MAX_DIM, return false);
    OP_CHECK_MAX_DIM(output2, MAX_DIM, return false);

    op::Shape output0Shape;
    OP_CHECK_BROADCAST_AND_INFER_SHAPE(input0, input1, output0Shape, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(output0, output0Shape, return false);

    op::Shape output1Shape;
    OP_CHECK_BROADCAST_AND_INFER_SHAPE(input0, input2, output1Shape, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(output1, output1Shape, return false);

    op::Shape output2Shape;
    OP_CHECK_BROADCAST_AND_INFER_SHAPE(input2, input3, output2Shape, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(output2, output2Shape, return false);

    return true;
}

static aclnnStatus CheckParams(const aclTensor* input0, const aclTensor* input1, const aclTensor* input2,
                           const aclTensor* input3, const aclTensor* input4, const aclTensor* mul0_x,
                           const aclTensor* mul1_x, const aclTensor* mul2_x, const aclTensor* mul3_x,
                           const aclTensor* add2_y, aclTensor* output0, aclTensor* output1,
                           aclTensor* output2)
{
    CHECK_RET(CheckNotNull(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x,
                        add2_y, output0, output1, output2), ACLNN_ERR_PARAM_NULLPTR);

    CHECK_RET(CheckDtypeValid(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x,
                            add2_y, output0, output1, output2), ACLNN_ERR_PARAM_INVALID);

    CHECK_RET(CheckShape(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x,
                      add2_y, output0, output1, output2), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAdamApplyOneGetWorkspaceSize(
    const aclTensor* input0, const aclTensor* input1, const aclTensor* input2,
    const aclTensor* input3, const aclTensor* input4, const aclTensor* mul0_x,
    const aclTensor* mul1_x, const aclTensor* mul2_x, const aclTensor* mul3_x,
    const aclTensor* add2_y, aclTensor* output0, aclTensor* output1,
    aclTensor* output2, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnAdamApplyOne, DFX_IN(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x, add2_y),
                    DFX_OUT(output0, output1, output2));

    auto ret = CheckParams(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x, mul3_x,
                        add2_y, output0, output1, output2);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    if (!input0->IsEmpty() && !input1->IsEmpty() && !input2->IsEmpty() && 
        !input3->IsEmpty() && !input4->IsEmpty() && !mul0_x->IsEmpty() && 
        !mul1_x->IsEmpty() && !mul2_x->IsEmpty() && !mul3_x->IsEmpty() && 
        !add2_y->IsEmpty()) {
        auto input0Contiguous = l0op::Contiguous(input0, uniqueExecutor.get());
        CHECK_RET(input0Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto input1Contiguous = l0op::Contiguous(input1, uniqueExecutor.get());
        CHECK_RET(input1Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto input2Contiguous = l0op::Contiguous(input2, uniqueExecutor.get());
        CHECK_RET(input2Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto input3Contiguous = l0op::Contiguous(input3, uniqueExecutor.get());
        CHECK_RET(input3Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto input4Contiguous = l0op::Contiguous(input4, uniqueExecutor.get());
        CHECK_RET(input4Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto mul0_xContiguous = l0op::Contiguous(mul0_x, uniqueExecutor.get());
        CHECK_RET(mul0_xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto mul1_xContiguous = l0op::Contiguous(mul1_x, uniqueExecutor.get());
        CHECK_RET(mul1_xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto mul2_xContiguous = l0op::Contiguous(mul2_x, uniqueExecutor.get());
        CHECK_RET(mul2_xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto mul3_xContiguous = l0op::Contiguous(mul3_x, uniqueExecutor.get());
        CHECK_RET(mul3_xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto add2_yContiguous = l0op::Contiguous(add2_y, uniqueExecutor.get());
        CHECK_RET(add2_yContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto [resOutput0, resOutput1, resOutput2] = l0op::AdamApplyOne(
            input0Contiguous, input1Contiguous, input2Contiguous, input3Contiguous, input4Contiguous,
            mul0_xContiguous, mul1_xContiguous, mul2_xContiguous, mul3_xContiguous, add2_yContiguous,
            output0, output1, output2, uniqueExecutor.get());
        CHECK_RET(resOutput0 != nullptr, ACLNN_ERR_INNER_NULLPTR);
        CHECK_RET(resOutput1 != nullptr, ACLNN_ERR_INNER_NULLPTR);
        CHECK_RET(resOutput2 != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto viewCopyResult0 = l0op::ViewCopy(resOutput0, output0, uniqueExecutor.get());
        CHECK_RET(viewCopyResult0 != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto viewCopyResult1 = l0op::ViewCopy(resOutput1, output1, uniqueExecutor.get());
        CHECK_RET(viewCopyResult1 != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto viewCopyResult2 = l0op::ViewCopy(resOutput2, output2, uniqueExecutor.get());
        CHECK_RET(viewCopyResult2 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAdamApplyOne(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                       aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAdamApplyOne);

    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
