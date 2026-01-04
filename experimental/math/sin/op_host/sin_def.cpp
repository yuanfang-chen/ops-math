/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sin.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {
class Sin : public OpDef {
public:
    explicit Sin(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->AICore()
            .AddConfig("ascend910b");

        OpAICoreConfig config310p;
        config310p.Input("x")
                  .ParamType(REQUIRED)
                  .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
                  .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        config310p.Output("y")
                  .ParamType(REQUIRED)
                  .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
                  .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->AICore()
            .AddConfig("ascend310p", config310p);
    }
};
OP_ADD(Sin); // 添加算子信息库
} // namespace ops