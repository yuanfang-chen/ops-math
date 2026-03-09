/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w_v2.cpp
 * \brief Operator definition for my_apply_adam_w_v2
 */

#include "register/op_impl_registry.h"

namespace ops {
namespace math {

// Operator definition using ge::Op registration
IMPL_OP(MyApplyAdamWV2)
    .Input("var", ge::DT_FLOAT)                // Input/Output: weight parameter
    .Input("m", ge::DT_FLOAT)                  // Input/Output: first moment
    .Input("v", ge::DT_FLOAT)                  // Input/Output: second moment
    .Input("max_grad_norm_optional", ge::DT_FLOAT)  // Input/Output (optional): for AMSGrad
    .Input("grad", ge::DT_FLOAT)               // Input: gradient
    .Input("step", ge::DT_INT64)               // Input: current step
    .Input("beta1_power", ge::DT_FLOAT)        // Input/Output: β₁^{t-1}
    .Input("beta2_power", ge::DT_FLOAT)        // Input/Output: β₂^{t-1}
    .Input("lr", ge::DT_FLOAT)                 // Input: learning rate (as scalar tensor)
    .Input("weight_decay", ge::DT_FLOAT)       // Input: weight decay coefficient (as scalar tensor)
    .Input("beta1", ge::DT_FLOAT)              // Input: beta1 decay rate (as scalar tensor)
    .Input("beta2", ge::DT_FLOAT)              // Input: beta2 decay rate (as scalar tensor)
    .Input("epsilon", ge::DT_FLOAT)            // Input: epsilon for stability (as scalar tensor)
    .Output("var", ge::DT_FLOAT)               // Output: updated weight
    .Output("m", ge::DT_FLOAT)                 // Output: updated first moment
    .Output("v", ge::DT_FLOAT)                 // Output: updated second moment
    .Output("max_grad_norm_optional", ge::DT_FLOAT)  // Output (optional): for AMSGrad
    .Attr("lr", ge::AttrValueType::FLOAT)      // Attribute: learning rate (float scalar)
    .Attr("beta1", ge::AttrValueType::FLOAT, 0.9)  // Attribute: beta1 (default 0.9)
    .Attr("beta2", ge::AttrValueType::FLOAT, 0.999)  // Attribute: beta2 (default 0.999)
    .Attr("weight_decay", ge::AttrValueType::FLOAT, 0.01)  // Attribute: weight decay (default 0.01)
    .Attr("epsilon", ge::AttrValueType::FLOAT, 1e-8)  // Attribute: epsilon (default 1e-8)
    .Attr("amsgrad", ge::AttrValueType::BOOL, false)  // Attribute: use AMSGrad (default false)
    .Attr("maximize", ge::AttrValueType::BOOL, false);  // Attribute: maximize mode (default false)

}  // namespace math
}  // namespace ops
