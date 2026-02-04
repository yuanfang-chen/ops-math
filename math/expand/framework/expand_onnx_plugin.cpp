/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "onnx_common.h"
#include "math/expand/op_graph/expand_proto.h"

using namespace ge;
using ge::Operator;
namespace domi {

static Status ParseParamsExpand(const Message* op_src, ge::Operator& op_dest)
{
    const ge::onnx::NodeProto* node = dynamic_cast<const ge::onnx::NodeProto*>(op_src);
    if (node == nullptr) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
        return FAILED;
    }

    // update attribute shape if given
    std::vector<int32_t> shape = {};
    for (auto attr : node->attribute()) {
        if (attr.name() == "shape") {
            for (auto axis : attr.ints()) {
                shape.push_back(axis);
            }
        }
    }

    op_dest.SetAttr("name", node->name());
    op_dest.SetAttr("shape", shape);

    // add dynamic input and out
    op_dest.DynamicInputRegister("args", node->input_size());
    op_dest.DynamicOutputRegister("output", 1);
    op_dest.SetAttr("original_type", "ai.onnx::11::Expand");
    return SUCCESS;
}

static Status ParseOpToGraphExpand(const ge::Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    std::vector<int32_t> shape;
    if (op.GetAttr("shape", shape) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "Failed to get shape from operator");
        return FAILED;
    }
    // there is default action in onnx
    if (shape.empty()) {
        OP_LOGE(GetOpName(op).c_str(), "must input the attr of shape");
        return FAILED;
    }

    auto data0 = op::Data((ori_name + "_data0").c_str()).set_attr_index(0);
    std::vector<Operator> inputs{data0};
    std::vector<std::pair<Operator, std::vector<size_t>>> output_indexs;

    int32_t dim = shape.size();
    auto trans_shape = Vec2Tensor<int32_t>(shape, {dim}, ge::DT_INT32);
    auto const_shape = op::Const((ori_name + "_Const").c_str()).set_attr_value(trans_shape);
    auto expand = op::Expand((ori_name + "_Expand").c_str()).set_input_x(data0).set_input_shape(const_shape);

    output_indexs.emplace_back(expand, vector<std::size_t>{0});
    graph.SetInputs(inputs).SetOutputs(output_indexs);
    return SUCCESS;
}
// register Expand op info to GE
REGISTER_CUSTOM_OP("PartitionedCall")
  .FrameworkType(ONNX)
  .OriginOpType({ge::AscendString("ai.onnx::8::Expand"),
                 ge::AscendString("ai.onnx::9::Expand"),
                 ge::AscendString("ai.onnx::10::Expand"),
                 ge::AscendString("ai.onnx::11::Expand"),
                 ge::AscendString("ai.onnx::12::Expand"),
                 ge::AscendString("ai.onnx::13::Expand"),
                 ge::AscendString("ai.onnx::14::Expand"),
                 ge::AscendString("ai.onnx::15::Expand"),
                 ge::AscendString("ai.onnx::16::Expand"),
                 ge::AscendString("ai.onnx::17::Expand"),
                 ge::AscendString("ai.onnx::18::Expand")})
  .ParseParamsFn(ParseParamsExpand)
  .ParseOpToGraphFn(ParseOpToGraphExpand)
  .ImplyType(ImplyType::TVM);
}  // namespace domi
