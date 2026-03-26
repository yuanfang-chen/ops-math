/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "es_math_ops.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"

#include "common/inc/error_util.h"
#include "trilu_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;

/**
 * @brief Define fusion trilu pattern
 * @details Support Ascend310B, Ascend310P, Ascend910
 *                  upper?
 *        x,       0 /          \ 1
 *      k(input),    /            \
 *      upper(attr)  x, diagonal(attr)   x, diagonal(attr)
 *        |           |                    |
 *        |           |                    |
 *      Trilu  =====> Tril                 Triu
 *        |           |                    |
 *        |           |                    |
 *        y           y                    y
 */

namespace ops {

static const std::string FUSION_PASS_NAME = "TriluFusionPass";
static const std::string ATTR_UPPER = "upper";
static const std::set<std::string> TRILU_SUPPORT_SOC_LIST = {"Ascend310B", "Ascend310P", "Ascend910"};

std::vector<PatternUniqPtr> TriluFusionPass::Patterns()
{
    OPS_LOG_D(FUSION_PASS_NAME.c_str(), "Enter Patterns for TriluFusionPass");
    std::vector<PatternUniqPtr> patternGraphs;
    auto graphBuilder = es::EsGraphBuilder(FUSION_PASS_NAME.c_str());

    auto x = graphBuilder.CreateInput(0);
    
    auto trilu_output = es::Trilu(x, 0, 0);
    
    auto graph = graphBuilder.BuildAndReset({trilu_output});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*trilu_output.GetProducer(), 0});

    patternGraphs.emplace_back(std::move(pattern));
    return patternGraphs;
}

bool TriluFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(FUSION_PASS_NAME.c_str(), "Enter MeetRequirements for TriluFusionPass");

    PlatformInfo platform_info;
    OptionalInfo optional_info;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
        false, FUSION_PASS_NAME.c_str(), "Get platform_info failed.");
    const std::string soc = platform_info.str_info.short_soc_version;
    bool is_supported_soc = (TRILU_SUPPORT_SOC_LIST.count(soc) > 0);
    OPS_LOG_D(FUSION_PASS_NAME.c_str(), "Platform short soc: %s", soc.c_str());
    if (!is_supported_soc) {
        OPS_LOG_D(FUSION_PASS_NAME.c_str(), "Only support Ascend310B, Ascend310P, Ascend910");
        return false;
    }

    NodeIo trilu_output;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(0, trilu_output) != SUCCESS, false, FUSION_PASS_NAME,
        "Failed to GetCapture tensor");

    auto triluNode = trilu_output.node;
    AscendString nodeName;
    triluNode.GetName(nodeName);

    // Check upper attribute
    int64_t upper = 0;
    if (triluNode.GetAttr(ATTR_UPPER.c_str(), upper) != SUCCESS) {
        OPS_LOG_D(FUSION_PASS_NAME.c_str(), "%s get upper attr failed", nodeName.GetString());
        return false;
    }
    if (upper != 0 && upper != 1) {
        OPS_LOG_D(FUSION_PASS_NAME.c_str(), "%s upper attr must be 0 or 1, got %ld", nodeName.GetString(), upper);
        return false;
    }

    // Check k input if exists
    if (triluNode.GetInputsSize() > 1) {
        NodeIo k_input;
        if (triluNode.GetInputNode(1, k_input) != SUCCESS) {
            OPS_LOG_D(FUSION_PASS_NAME.c_str(), "%s get k input node failed", nodeName.GetString());
            return false;
        }
        
        // Check if k is const
        AscendString k_node_type;
        k_input.node.GetType(k_node_type);
        if (std::string(k_node_type.GetString()) != "Const") {
            OPS_LOG_D(FUSION_PASS_NAME.c_str(), "%s k input must be const", nodeName.GetString());
            return false;
        }
        
        // Check k shape: must be scalar or 1-element array
        TensorDesc k_desc;
        k_input.node.GetOutputDesc(0, k_desc);
        auto k_shape = k_desc.GetShape().GetDims();
        if (!(k_shape.empty() || (k_shape.size() == 1 && k_shape[0] == 1))) {
            OPS_LOG_D(FUSION_PASS_NAME.c_str(), "%s k input shape must be scalar or 1-element array", nodeName.GetString());
            return false;
        }
        
        // Check k data type: must be int32 or int64
        DataType k_dtype = k_desc.GetDataType();
        if (k_dtype != DT_INT32 && k_dtype != DT_INT64) {
            OPS_LOG_D(FUSION_PASS_NAME.c_str(), "%s k input dtype must be int32 or int64", nodeName.GetString());
            return false;
        }
    }

    return true;
}

GraphUniqPtr TriluFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(FUSION_PASS_NAME.c_str(), "Enter Replacement for TriluFusionPass");
    std::vector<SubgraphInput> subGraphInputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subGraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subGraphInputs, inputShapes, inputDtypes, inputFormats);

    // Get trilu node to extract attributes
    NodeIo trilu_output;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(0, trilu_output) != SUCCESS, nullptr, FUSION_PASS_NAME,
        "Failed to GetCapture tensor");

    auto triluNode = trilu_output.node;
    
    // Get upper attribute
    int64_t upper = 0;
    if (triluNode.GetAttr(ATTR_UPPER.c_str(), upper) != SUCCESS) {
        OPS_LOG_E(FUSION_PASS_NAME.c_str(), "Get upper attr failed");
        return nullptr;
    }

    // Get diagonal value from k input if exists
    int64_t diagonal = 0;
    if (triluNode.GetInputsSize() > 1) {
        NodeIo k_input;
        if (triluNode.GetInputNode(1, k_input) == SUCCESS) {
            Tensor const_tensor;
            if (k_input.node.GetAttr("value", const_tensor) == SUCCESS) {
                DataType k_dtype = const_tensor.GetTensorDesc().GetDataType();
                const uint8_t* data_ptr = const_tensor.GetData();
                if (k_dtype == DT_INT32) {
                    diagonal = static_cast<int64_t>(*reinterpret_cast<const int32_t*>(data_ptr));
                } else if (k_dtype == DT_INT64) {
                    diagonal = *reinterpret_cast<const int64_t*>(data_ptr);
                }
            }
        }
    }

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");
    auto r_x = replaceGraphBuilder.CreateInput(0, "x", inputDtypes[0], inputFormats[0], inputShapes[0].GetDims());

    es::EsTensorHolder output;
    if (upper == 0) {
        // Replace with Tril
        output = es::Tril(r_x, diagonal);
    } else {
        // Replace with Triu
        output = es::Triu(r_x, diagonal);
    }

    // Refresh format
    GNode outputNode = *output.GetProducer();
    auto outputNodeFormat = inputFormats[0];
    TensorDesc outputInputDesc;
    outputNode.GetInputDesc(0, outputInputDesc);
    outputInputDesc.SetFormat(outputNodeFormat);
    outputNode.UpdateInputDesc(0, outputInputDesc);

    // Replace output
    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({output});

    // InferShape
    if (InferShape(replaceGraph, subGraphInputs) != SUCCESS) {
        OPS_LOG_E(FUSION_PASS_NAME.c_str(), "Infershape for replacement failed.");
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
    OPS_LOG_D(FUSION_PASS_NAME.c_str(), "Begin infershape for replacements.");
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