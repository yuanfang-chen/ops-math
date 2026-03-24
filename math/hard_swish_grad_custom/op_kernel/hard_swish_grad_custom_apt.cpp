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
 * ile hard_swish_grad_custom_apt.cpp
 * rief kernel entry for hard swish grad custom
 */

#include "op_kernel/op_kernel.h"
#include "arch35/hard_swish_grad_custom_dag.h"

namespace ops {
class HardSwishGradCustomKernel : public OpKernel {
public:
    using OpKernel::OpKernel;
    ge::graphStatus Compute(gert::ComputeContext* context) override {
        return HardSwishGradCustom::Run(context);
    }
};

OP_KERNEL_ADD(HardSwishGradCustomKernel, HardSwishGradCustom);
} // namespace