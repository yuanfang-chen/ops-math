/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_hard_swish_grad_custom.h"
#include "op_api/aclnn_utils.h"

namespace aclnn {
aclError HardSwishGradCustom(const aclTensor *dy, const aclTensor *x, aclTensor *dx) {
    ACLNN_CALL_CHECK_NULL(dy, x, dx);
    ACLNN_CALL_CHECK_DTYPE(dy->GetDataType(), ACL_FLOAT16, ACL_FLOAT, ACL_BFLOAT16);
    ACLNN_CALL_CHECK_DTYPE(x->GetDataType(), ACL_FLOAT16, ACL_FLOAT, ACL_BFLOAT16);
    ACLNN_CALL_CHECK_SHAPE(dy->GetShape(), x->GetShape());
    return ACL_SUCCESS;
}
}

aclError ACL_CALL aclnnHardSwishGradCustom(const aclTensor *dy, const aclTensor *x, aclTensor *dx) {
    ACLNN_PROFILING_START(aclnnHardSwishGradCustom);
    aclError ret = aclnn::HardSwishGradCustom(dy, x, dx);
    ACLNN_PROFILING_END(aclnnHardSwishGradCustom);
    return ret;
}