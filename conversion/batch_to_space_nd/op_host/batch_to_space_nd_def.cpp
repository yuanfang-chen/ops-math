/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::DataType> VALUE_DATA_TYPE_ALL{
    ge::DT_INT8,   ge::DT_UINT8,  ge::DT_INT16,  ge::DT_UINT16,    ge::DT_INT32,
    ge::DT_UINT32, ge::DT_INT64,  ge::DT_UINT64, ge::DT_BF16,      ge::DT_FLOAT16,
    ge::DT_FLOAT,  ge::DT_DOUBLE, ge::DT_BOOL,   ge::DT_COMPLEX32, ge::DT_COMPLEX64,
};
static const std::vector<ge::DataType> INDEX_DATA_TYPE_ALL{ge::DT_INT32, ge::DT_INT64};
static const std::vector<ge::DataType> VALUE_DATA_TYPE_LIST = [] {
    std::vector<ge::DataType> v;
    v.reserve(VALUE_DATA_TYPE_ALL.size() * INDEX_DATA_TYPE_ALL.size());
    for (size_t i = 0; i < INDEX_DATA_TYPE_ALL.size(); ++i) {
        v.insert(v.end(), VALUE_DATA_TYPE_ALL.begin(), VALUE_DATA_TYPE_ALL.end());
    }
    return v;
}();
static const std::vector<ge::DataType> INDEX_DATA_TYPE_LIST = [] {
    std::vector<ge::DataType> v;
    v.reserve(VALUE_DATA_TYPE_ALL.size() * INDEX_DATA_TYPE_ALL.size());
    for (auto type : INDEX_DATA_TYPE_ALL) {
        v.insert(v.end(), VALUE_DATA_TYPE_ALL.size(), type);
    }
    return v;
}();
static const auto DATA_FORMAT_LIST =
    std::vector<ge::Format>(VALUE_DATA_TYPE_ALL.size() * INDEX_DATA_TYPE_ALL.size(), ge::FORMAT_ND);

class BatchToSpaceND : public OpDef {
public:
    explicit BatchToSpaceND(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType(VALUE_DATA_TYPE_LIST).Format(DATA_FORMAT_LIST);
        // block_shape 参数（1D 张量）
        this->Input("block_shape").ParamType(REQUIRED).DataType(INDEX_DATA_TYPE_LIST).Format(DATA_FORMAT_LIST);
        // crops 参数（2D 张量）
        this->Input("crops").ParamType(REQUIRED).DataType(INDEX_DATA_TYPE_LIST).Format(DATA_FORMAT_LIST);
        // 输出张量 y
        this->Output("y").ParamType(REQUIRED).DataType(VALUE_DATA_TYPE_LIST).Format(DATA_FORMAT_LIST);

        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "batch_to_space_nd_apt");

        this->AICore().AddConfig("ascend950", aicore_config);
    }
};

OP_ADD(BatchToSpaceND);
} // namespace ops
