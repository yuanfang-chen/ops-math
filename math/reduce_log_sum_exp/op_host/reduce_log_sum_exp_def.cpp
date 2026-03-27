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
 * \file reduce_log_sum_exp_def.cpp
 * \brief op definition for reduce_log_sum_exp
 */

#include <vector>

#include "register/op_def_registry.h"

namespace ops {
namespace {
static const std::vector<ge::DataType> kDataType = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT,
                                                    ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16};
static const std::vector<ge::Format> kFormat = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
static const std::vector<ge::DataType> kAxesDataType = {ge::DT_INT32, ge::DT_INT64, ge::DT_INT32,
                                                        ge::DT_INT64, ge::DT_INT32, ge::DT_INT64};
}  // namespace

class ReduceLogSumExp : public OpDef {
public:
    explicit ReduceLogSumExp(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType(kDataType).UnknownShapeFormat(kFormat);

        this->Input("axes")
            .ParamType(REQUIRED)
            .ValueDepend(OPTIONAL)
            .DataType(kAxesDataType)
            .UnknownShapeFormat(kFormat);

        this->Output("y").ParamType(REQUIRED).DataType(kDataType).UnknownShapeFormat(kFormat);
        this->Attr("keep_dims").AttrType(OPTIONAL).Bool(false);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};

OP_ADD(ReduceLogSumExp);
}  // namespace ops
