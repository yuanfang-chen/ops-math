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
 * \file hypot.cpp
 * \brief
 */

#include "hypot_tiling.h"
#include "register/op_def_registry.h"
#include <iostream>
namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    HypotTilingData tiling;
    const auto shape0 = context->GetInputTensor(0)->GetOriginShape();
    const auto shape1 = context->GetInputTensor(1)->GetOriginShape();

    uint8_t nOutputDims = std::max(shape0.GetDimNum(), shape1.GetDimNum());
    uint32_t arr0[8];
    for (int i = 0; i < nOutputDims; i++) {
        if (shape0.GetDimNum() + i >= nOutputDims) {
            arr0[i] = shape0.GetDim(shape0.GetDimNum() - nOutputDims + i);
        } else {
            arr0[i] = 1;
        }
    }
    uint32_t arr1[8];
    for (int i = 0; i < nOutputDims; i++) {
        if (shape1.GetDimNum() + i >= nOutputDims) {
            arr1[i] = shape1.GetDim(shape1.GetDimNum() - nOutputDims + i);
        } else {
            arr1[i] = 1;
        }
    }
    uint32_t tmp0[8], tmp1[8];
    int wp = 0;
    auto flush = [&](uint32_t& p0, uint32_t& p1, int& cnt) {
        if (cnt == 0) return;
        tmp0[wp] = static_cast<uint32_t>(p0);
        tmp1[wp] = static_cast<uint32_t>(p1);
        ++wp;
        cnt = 0;
        p0 = p1 = 1;
    };
    uint32_t prod0 = 1, prod1 = 1;
    int cnt = 0;

    for (int rp = nOutputDims - 1; rp >= 0; --rp) {
        if (arr0[rp] != 1 && arr1[rp] != 1) {
            prod0 *= arr0[rp];
            prod1 *= arr1[rp];
            ++cnt;
        } else {
            flush(prod0, prod1, cnt);
            tmp0[wp] = arr0[rp];
            tmp1[wp] = arr1[rp];
            ++wp;
        }
    }
    flush(prod0, prod1, cnt);

    nOutputDims = wp;
    for (int i = 0; i < nOutputDims; ++i) {
        arr0[i] = tmp0[nOutputDims - 1 - i];
        arr1[i] = tmp1[nOutputDims - 1 - i];
    }

    uint32_t arr[8];
    uint32_t outputSize = 1;
    bool isBroadcast = false;
    int need_broadcast_dims = 0;
    for (int i = 0; i < nOutputDims; i++) {
        if (arr0[i] != arr1[i]) {
            isBroadcast = true;
            need_broadcast_dims++;
        }
        arr[i] = std::max(arr0[i], arr1[i]);
        outputSize *= arr[i];
    }
    tiling.set_mmInputDims(arr0);
    tiling.set_mmOtherDims(arr1);
    tiling.set_totalSize(outputSize);
    tiling.set_nOutputDims(nOutputDims);
    tiling.set_mmOutputDims(arr);

    uint32_t size = outputSize;
    uint32_t aivNum = 40; // Ascend910B
    auto dt = context->GetInputTensor(0)->GetDataType();
    int DataTypeSize = 0;
    if (dt == ge::DT_FLOAT) {
        DataTypeSize = 4;
    } else {
        DataTypeSize = 2;
    }
    uint32_t blockSize = 512;
    int max_size_per_iter = DataTypeSize == 4 ? 15 * 1024 : 13 * 1024;
    if (!isBroadcast) {
        context->SetTilingKey(1);
    } else if (need_broadcast_dims == 1) {
        bool use_sca = true;
        if (nOutputDims == 2) {
            int H = arr[0];
            int W = arr[1];
            if (arr0[0] == 1 || arr1[0] == 1) {
                size = W;
                use_sca = false;
                context->SetTilingKey(4);
            } else {
                use_sca = false;
                size = H;
                blockSize = DataTypeSize;
                context->SetTilingKey(5);
            }
        } else if (nOutputDims == 3) {
            int D = arr[0];
            int H = arr[1];
            int W = arr[2];
            if (W < max_size_per_iter) {
                use_sca = false;
                size = D;
                blockSize = DataTypeSize;
                context->SetTilingKey(6);
            }
        }
        if (use_sca) {
            context->SetTilingKey(3);
        }
    } else {
        context->SetTilingKey(3);
    }

    uint32_t blockNum = (size * DataTypeSize + blockSize - 1) / blockSize;
    aivNum = std::min(aivNum, blockNum);

    uint32_t smallSize = blockNum / aivNum * blockSize / DataTypeSize;
    uint32_t incSize = blockSize / DataTypeSize;
    uint16_t formerNum = blockNum % aivNum;
    tiling.set_smallSize(smallSize);
    tiling.set_incSize(incSize);
    tiling.set_formerNum(formerNum);
    context->SetBlockDim(aivNum);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class Hypot : public OpDef {
public:
    explicit Hypot(const char* name) : OpDef(name) {
        this->Input("input")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Hypot);
} // namespace ops
