/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file stateless_randperm_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace  ops{
static const std::vector<ge::DataType> nDtype = {
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT64, /* ge::DT_INT64 8, */ ge::DT_INT64, ge::DT_INT64,
};

static const std::vector<ge::DataType> outDtype = {
    ge::DT_INT64, ge::DT_INT32, ge::DT_INT16, ge::DT_UINT8, ge::DT_INT8,
    ge::DT_DOUBLE, /* ge::DT_FLOAT32, */ ge::DT_FLOAT16, ge::DT_BF16,
};

static const std::vector<ge::Format> format = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, 
    ge::FORMAT_ND, /* ge::FORMAT_ND, */ ge::FORMAT_ND, ge::FORMAT_ND, 
};

class StatelessRandPerm: public OpDef { 
public:
    explicit StatelessRandPerm(const char* name) : OpDef(name) {
        StatelessRandPermFor910_95();
    }

private: 
    void StatelessRandPermFor910_95() {
        this->Input("n")
            .ParamType(REQUIRED)
            .DataType(nDtype)
            .Format(format)
            .UnknownShapeFormat(format);
        
        this->Input("seed")
            .ParamType(REQUIRED)
            .DataType(outDtype)
            .Format(format)
            .UnknownShapeFormat(format);

        this->Input("offset")
            .ParamType(REQUIRED)
            .DataType(nDtype)
            .Format(format)
            .UnknownShapeFormat(format);

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(outDtype)
            .Format(format)
            .UnknownShapeFormat(format);
        
        this->Attr("layout").AttrType(OPTIONAL).Int(0);
        this->Attr("dtype"). AttrType(OPTIONAL).Int(ge::DT_INT64);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "stateless_randperm_apt");
        this->AICore().AddConfig("ascend910_95", aicoreConfig);
    }
};

OP_ADD(StatelessRandPerm);
};