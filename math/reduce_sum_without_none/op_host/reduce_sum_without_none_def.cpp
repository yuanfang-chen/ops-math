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
 * \file reduce_sum_without_none_def.cpp
 * \brief aicore info for reduce sum without none op
 */

#include "register/op_def_registry.h"

namespace ops {

// 数据类型支持列表
static const std::vector<ge::DataType> dataType = {
    ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16,
    ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16
};

static const std::vector<ge::Format> format = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
};

// axes 数据类型支持列表
static const std::vector<ge::DataType> axesDataType = {
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64
};

class ReduceSumWithoutNone : public OpDef {
public:
    explicit ReduceSumWithoutNone(const char* name) : OpDef(name)
    {
        // 输入 x
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .UnknownShapeFormat(format);

        // 输入 axes
        this->Input("axes")
            .ParamType(REQUIRED)
            .ValueDepend(OPTIONAL)
            .DataType(axesDataType)
            .UnknownShapeFormat(format);

        // 输出 y
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(dataType)
            .UnknownShapeFormat(format);

        // 属性 keep_dims
        this->Attr("keep_dims")
            .AttrType(OPTIONAL)
            .Bool(false);

        // AICore 配置
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "reduce_sum_without_none");
        
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};

OP_ADD(ReduceSumWithoutNone);

}  // namespace ops
