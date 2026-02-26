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
 * \file my_tensor_equal_tiling_arch32.h
 * \brief MyTensorEqual tiling header for Ascend910B
 */

#ifndef MY_TENSOR_EQUAL_TILING_ARCH32_H_
#define MY_TENSOR_EQUAL_TILING_ARCH32_H_

#include "my_tensor_equal_tiling_data.h"
#include "log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "util/math_util.h"
#include "platform/platform_ascendc.h"

namespace optiling {

const static size_t INPUT_X = 0;
const static size_t INPUT_Y = 1;
const static size_t OUTPUT_Z = 0;

const static int64_t SINGLE_CORE = 1;
const static int64_t MIN_CORE_PROCESS = 2048;
const static int64_t DOUBLE_BUFFER = 2;
const static int64_t DOUBLE_INPUT = 2;
const static int64_t RESERVED_UB_SIZE = 512;
const static int64_t WORKSPACE_SAVE_SIZE = 32;
const static int64_t EMPTY_SHAPE_TILINGKEY = 101;
const static int64_t DIFFER_SHAPE_TILINGKEY = 111;
const static int64_t NORMAL_SHAPE_TILINGKEY = 121;

const std::set<ge::DataType> INPUT_SUPPORT_DTYPE_SET = {
    ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BOOL,
    ge::DT_INT8, ge::DT_UINT8, ge::DT_INT16, ge::DT_UINT16,
    ge::DT_INT32, ge::DT_UINT32, ge::DT_INT64, ge::DT_UINT64
};

struct MyTensorEqualCompileInfo {
    int64_t totalCoreNum = 0;
    int64_t ubSizePlatForm = 0;
};

class MyTensorEqualTiling {
public:
    MyTensorEqualTiling(gert::TilingContext* context) : context_(context), opName_(context->GetNodeName()) {}
    ~MyTensorEqualTiling() = default;

    ge::graphStatus DoTiling() {
        auto ret = GetPlatformInfo();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ret = GetShapeAttrsInfo();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        if (!IsCapable()) {
            return ge::GRAPH_FAILED;
        }
        ret = DoOpTiling();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ret = DoLibApiTiling();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ret = GetWorkspaceSize();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ret = PostTiling();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        DumpTilingInfo();
        return ge::GRAPH_SUCCESS;
    }

private:
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus CheckDType();
    ge::graphStatus GetShapeAttrsInfo();
    bool IsCapable();
    ge::graphStatus DoOpTiling();
    ge::graphStatus DoLibApiTiling();
    uint64_t GetTilingKey() const;
    ge::graphStatus GetWorkspaceSize();
    ge::graphStatus PostTiling();
    void SetTilingData();
    void DumpTilingInfo();

    gert::TilingContext* context_ = nullptr;
    const char* opName_ = nullptr;
    MyTensorEqualTilingData tilingData_;

    int64_t totalCoreNum_ = 0;
    int64_t ubSize_ = 0;
    ge::DataType inputXDType_ = ge::DT_UNDEFINED;
    ge::DataType inputYDType_ = ge::DT_UNDEFINED;
    ge::DataType outputDType_ = ge::DT_UNDEFINED;
    int64_t inputDtypeSize_ = 0;
    int64_t inputShapeSize_ = 0;
    int64_t usedCoreNum_ = 0;
    int64_t platformUbFactor_ = 0;
    int64_t ubFactor_ = 0;
    int64_t perCoreLoopTimes_ = 0;
    int64_t tailCoreLoopTimes_ = 0;
    int64_t perCoreTailFactor_ = 0;
    int64_t tailCoreTailFactor_ = 0;
    int64_t tilingKey_ = NORMAL_SHAPE_TILINGKEY;
    int64_t vRegSize_ = 0;
};

ge::graphStatus Tiling4MyTensorEqual(gert::TilingContext* context);
ge::graphStatus TilingPrepare4MyTensorEqual(gert::TilingParseContext* context);

}

#endif  // MY_TENSOR_EQUAL_TILING_ARCH32_H_
