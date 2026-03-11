/**

Copyright 2019 Huawei Technologies Co., Ltd
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/
/*!\file expand_plugin.cpp

\brief
*/
#include "onnx_common.h"
#include "stub_ops.h"
#include "op_math_proto_extend.h"
#include "math/maximum/op_graph/maximum_proto.h"
#include "math/expand/op_graph/expand_proto.h"

using namespace ge;
namespace domi {
using NodeProto = ge::onnx::NodeProto;
// using OpDesc = std::shared_ptrge::OpDesc;

static Status ParseParamsExpand(const Message* op_src, ge::Operator& op_dest) {
    OP_LOGE(GetOpName(op_dest).c_str(), "Enter math ParseParamsExpand.");

    const NodeProto* node = dynamic_cast<const NodeProto*>(op_src);
    if (nullptr == node) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
        return FAILED;
    }

    // auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(op_dest);
    op_dest.DynamicInputRegister("args", 2);
    op_dest.DynamicOutputRegister("y", 1);
    op_dest.SetAttr("name", node->name());
    return SUCCESS;
}

/**

@brief Adjusts the output shape according to ONNX Runtime's broadcast rules.
ONNX Runtime allows the target shape's dimension of 1 to be replaced by
the input's corresponding dimension (right-aligned comparison).
The adjusted shape is computed as max(input_shape[i], target_shape[i])
after aligning the shapes to the right.
*/
static Status ParseOpToGraphExpand(const ge::Operator& op, Graph& graph) {
    OP_LOGE(GetOpName(op).c_str(), "Enter math ParseOpToGraphExpand.");
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }
    // Create Data operators for the two inputs: input tensor and shape tensor
    auto data_x = op::Data((ori_name + "_data_x").c_str()).set_attr_index(0);
    auto data_shape = op::Data((ori_name + "_data_shape").c_str()).set_attr_index(1);

    // Get the input shape using Shape operator
    auto shape_x = op::Shape((ori_name + "_shape_x").c_str())
        .set_input_x(data_x)
        .set_attr_dtype(DT_INT64);

    // Compute adjusted broadcast shape:
    // For each dimension (after right alignment), the adjusted dimension is
    // the maximum of input_shape[i] and output_shape[i].
    // This implements ONNX Runtime's behavior where output_shape[i]=1 gets
    // replaced with input_shape[i].
    auto adjusted_shape = op::Maximum((ori_name + "_adjusted_shape").c_str())
        .set_input_x1(shape_x)
        .set_input_x2(data_shape);

    // Call NPU's Expand operator with the adjusted shape
    auto expand = op::Expand((ori_name + "_expand").c_str())
        .set_input_x(data_x)
        .set_input_shape(adjusted_shape);

    std::vector<ge::Operator> inputs = {data_x, data_shape};
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> output_indexs;
    output_indexs.emplace_back(expand, std::vector<size_t>{0});
    graph.SetInputs(inputs).SetOutputs(output_indexs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("Expand")
    .FrameworkType(ONNX)
    .OriginOpType({ ge::AscendString("ai.onnx::8::Expand"),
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
} // namespace domi