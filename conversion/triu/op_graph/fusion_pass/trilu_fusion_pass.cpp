/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "trilu_fusion_pass.h"
#include "ge/es_graph_builder.h"
#include "ge/compliant_node_builder.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "log/log.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {

const std::string FUSION_PASS_NAME = "TriluFusionPass";
const int64_t CAPTURE_TENSOR_IDX_X = 0l;
const int64_t CAPTURE_TENSOR_IDX_K = 1l;

std::vector<PatternUniqPtr> TriluFusionPass::Patterns()
{
    OP_LOGD(FUSION_PASS_NAME.c_str(), "Enter Patterns for TriluFusionPass");
    std::vector<PatternUniqPtr> patternGraphs;
    auto graphBuilder = es::EsGraphBuilder(FUSION_PASS_NAME.c_str());

    auto x = graphBuilder.CreateInput(0);
    auto k = graphBuilder.CreateInput(1);

    auto graph = graphBuilder.BuildAndReset({x, k});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*x.GetProducer(), 0});
    pattern->CaptureTensor({*k.GetProducer(), 0});

    patternGraphs.emplace_back(std::move(pattern));
    return patternGraphs;
}

bool TriluFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OP_LOGD(FUSION_PASS_NAME.c_str(), "Enter MeetRequirements for TriluFusionPass");

    PlatformInfo platform_info;
    OptionalInfo optional_info;

    NodeIo x_input;
    if (match_result->GetCapturedTensor(CAPTURE_TENSOR_IDX_X, x_input) != SUCCESS) {
        OP_LOGD(FUSION_PASS_NAME.c_str(), "Failed to get captured x tensor");
        return false;
    }

    auto triluNode = x_input.node;
    AscendString nodeName;
    triluNode.GetName(nodeName);

    AscendString nodeType;
    triluNode.GetType(nodeType);
    // if (nodeType != std::string("Trilu")) {
    //     OP_LOGD(FUSION_PASS_NAME.c_str(), "Node %s is not Trilu type", nodeName.GetString());
    //     return false;
    // }

    int64_t upper = 0;
    if (triluNode.GetAttr("upper", upper) != SUCCESS) {
        OP_LOGD(FUSION_PASS_NAME.c_str(), "Node %s has no upper attr, using default 0", nodeName.GetString());
        upper = 0;
    }

    if (upper != 0 && upper != 1) {
        OP_LOGD(FUSION_PASS_NAME.c_str(), "Node %s upper attr only supports 0 or 1, got %ld",
                nodeName.GetString(), upper);
        return false;
    }

    int32_t diagonal = 0;
    if (triluNode.GetInputsSize() > 1) {
        NodeIo k_input;
        if (match_result->GetCapturedTensor(CAPTURE_TENSOR_IDX_K, k_input) == SUCCESS) {
            auto kNode = k_input.node;
            TensorDesc kDesc;
            if (kNode.GetOutputDesc(k_input.index, kDesc) == SUCCESS) {
                auto kShape = kDesc.GetShape().GetDims();
                auto kDim = kShape.size();
                if (kDim != 0 && !(kDim == 1 && kShape[0] == 1)) {
                    OP_LOGD(FUSION_PASS_NAME.c_str(), "Node %s has invalid input k shape", nodeName.GetString());
                    return false;
                }
                DataType kDtype = kDesc.GetDataType();
                if (kDtype != DT_INT32 && kDtype != DT_INT64) {
                    OP_LOGD(FUSION_PASS_NAME.c_str(),
                            "Node %s input k only support int32/int64 in AICORE", nodeName.GetString());
                    return false;
                }
            }
        }
    }

    return true;
}

GraphUniqPtr TriluFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OP_LOGD(FUSION_PASS_NAME.c_str(), "Enter Replacement for TriluFusionPass");
    std::vector<SubgraphInput> subGraphInputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subGraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subGraphInputs, inputShapes, inputDtypes, inputFormats);

    NodeIo x_input;
    if (match_result->GetCapturedTensor(CAPTURE_TENSOR_IDX_X, x_input) != SUCCESS) {
        OP_LOGE(FUSION_PASS_NAME.c_str(), "Failed to get captured x tensor");
        return nullptr;
    }

    auto triluNode = x_input.node;
    int64_t upper = 0;
    triluNode.GetAttr("upper", upper);

    int32_t diagonal = 0;
    if (triluNode.GetInputsSize() > 1) {
        NodeIo k_input;
        if (match_result->GetCapturedTensor(CAPTURE_TENSOR_IDX_K, k_input) == SUCCESS) {
            auto kNode = k_input.node;
            TensorDesc kDesc;
            if (kNode.GetOutputDesc(k_input.index, kDesc) == SUCCESS) {
                DataType kDtype = kDesc.GetDataType();
            }
        }
    }

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");
    auto x_input_tensor = replaceGraphBuilder.CreateInput(
        0, "x", inputDtypes[0], inputFormats[0], inputShapes[0].GetDims());

    std::string targetType = (upper == 1) ? "Triu" : "Tril";

    GNode targetNode = es::CompliantNodeBuilder(replaceGraphBuilder.GetCGraphBuilder()->GetGraph())
        .OpType(targetType.c_str())
        .Name(replaceGraphBuilder.GetCGraphBuilder()->GenerateNodeName(targetType.c_str()).GetString())
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({{"diagonal", es::CompliantNodeBuilder::kEsAttrOptional, "VT_INT", ge::es::CreateFrom(static_cast<int64_t>(diagonal))}})
        .InstanceOutputShape("y", inputShapes[0].GetDims())
        .InstanceOutputDataType("y", inputDtypes[0])
        .InstanceOutputFormat("y", inputFormats[0])
        .Build();

    ge::es::AddEdgeAndUpdatePeerDesc(*replaceGraphBuilder.GetCGraphBuilder()->GetGraph(),
                                     *x_input_tensor.GetProducer(), 0, targetNode, 0);

    TensorDesc outputDesc;
    targetNode.GetOutputDesc(0, outputDesc);
    outputDesc.SetFormat(inputFormats[0]);
    outputDesc.SetShape(inputShapes[0]);
    outputDesc.SetDataType(inputDtypes[0]);
    targetNode.UpdateOutputDesc(0, outputDesc);

    TensorDesc yDesc;
    targetNode.GetOutputDesc(0, yDesc);
    auto yTensor = es::EsTensorHolder(replaceGraphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(targetNode, 0));

    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({yTensor});

    if (InferShape(replaceGraph, subGraphInputs) != SUCCESS) {
        OP_LOGE(FUSION_PASS_NAME.c_str(), "InferShape for replacement failed.");
        return nullptr;
    }

    return replaceGraph;
}

static void GetInputsInfo(
    const std::vector<SubgraphInput>& subGraphInputs, std::vector<Shape>& inputShapes,
    std::vector<DataType>& inputDtypes, std::vector<Format>& inputFormats)
{
    for (const auto& subGraphInput : subGraphInputs) {
        auto matchNode = subGraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        AscendString nodeType;
        matchNode.node.GetType(nodeType);
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
        inputDtypes.emplace_back(tensorDesc.GetDataType());
        inputFormats.emplace_back(tensorDesc.GetFormat());
    }
}

static Status InferShape(const GraphUniqPtr& replaceGraph, const std::vector<SubgraphInput>& subGraphInputs)
{
    OP_LOGD(FUSION_PASS_NAME.c_str(), "Begin infershape for replacements.");
    std::vector<Shape> inputShapes;
    for (const auto& subGraphInput : subGraphInputs) {
        auto matchNode = subGraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

REG_FUSION_PASS(TriluFusionPass).Stage(CustomPassStage::kAfterInferShape);

} // namespace ops