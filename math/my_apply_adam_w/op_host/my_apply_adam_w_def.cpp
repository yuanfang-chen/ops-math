/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file my_apply_adam_w_def.cpp
 * @brief Operator definition for my_apply_adam_w
 */

#include "register/op_def_registry.h"

namespace ops {
class MyApplyAdamW : public OpDef {
public:
    explicit MyApplyAdamW(const char* name) : OpDef(name)
    {
        // Input: var (model parameters, in-place output)
        this->Input("var")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BFLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // Input: m (first moment, in-place output)
        this->Input("m")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BFLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // Input: v (second moment, in-place output)
        this->Input("v")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BFLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // Input: grad (gradient)
        this->Input("grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BFLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // Input: lr (learning rate, scalar)
        this->Input("lr")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BFLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input: beta1 (first moment decay coefficient, scalar)
        this->Input("beta1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BFLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input: beta2 (second moment decay coefficient, scalar)
        this->Input("beta2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BFLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input: eps (numerical stability term, scalar)
        this->Input("eps")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BFLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input: weight_decay (weight decay coefficient, scalar)
        this->Input("weight_decay")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BFLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input: beta1_power (beta1^t, scalar)
        this->Input("beta1_power")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BFLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input: beta2_power (beta2^t, scalar)
        this->Input("beta2_power")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BFLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Output: var (updated model parameters, in-place)
        this->Output("var")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BFLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // Output: m (updated first moment, in-place)
        this->Output("m")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BFLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // Output: v (updated second moment, in-place)
        this->Output("v")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BFLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // AI Core configuration - simplified for ascend910b only
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "my_apply_adam_w_apt")
            .ExtendCfgInfo("opInterface.value", "my_apply_adam_w");
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};

OP_ADD(MyApplyAdamW);
} // namespace ops
