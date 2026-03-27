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
 * \file reduce_all_def.cpp
 * \brief aicore info for reduceAll op
 */
#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::DataType> kDataTypes = {ge::DT_BOOL, ge::DT_BOOL};

static const std::vector<ge::Format> kFormats = {ge::FORMAT_ND, ge::FORMAT_ND};

static const std::vector<ge::DataType> kAxesDataTypes = {ge::DT_INT32, ge::DT_INT64};

class ReduceAll : public OpDef {
public:
    explicit ReduceAll(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType(kDataTypes).Format(kFormats).UnknownShapeFormat(kFormats);

        this->Input("axes")
            .ParamType(REQUIRED)
            .ValueDepend(OPTIONAL)
            .DataType(kAxesDataTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats);

        this->Output("y").ParamType(REQUIRED).DataType(kDataTypes).Format(kFormats).UnknownShapeFormat(kFormats);

        this->Attr("keep_dims").AttrType(OPTIONAL).Bool(false);
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(ReduceAll);
} // namespace ops
