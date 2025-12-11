/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include "register/op_def_registry.h"

namespace ops {

class BitwiseAnd : public OpDef {
public:
    explicit BitwiseAnd(const char* name) : OpDef(name) {
        // 定义输入x
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT16, ge::DT_UINT16, ge::DT_INT32})
            .Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
        
        // 定义输入y
        this->Input("y")
            .DataType({ge::DT_INT16, ge::DT_UINT16, ge::DT_INT32})
            .Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
        
        // 定义输出out
        this->Output("out")
            .DataType({ge::DT_INT16, ge::DT_UINT16, ge::DT_INT32})
            .Format({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND,ge::FORMAT_ND,ge::FORMAT_ND});
        
        // 适配昇腾910B
        this->AICore().AddConfig("ascend910b");
    }
};


OP_ADD(BitwiseAnd);

} // namespace ops