/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
// #include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "ge/compliant_node_builder.h"
#include "log/log.h"
#include "../../../op_graph/fusion_pass/trilu_fusion_pass.h"
#include "register/register_custom_pass.h"

// using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace fusion;
using namespace ops;

class TriluFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910_93";
        optiCompilationInfo.soc_version = "Ascend910_93";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }

    void SetUp() override
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910_93";
        optiCompilationInfo.soc_version = "Ascend910_93";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }

    std::shared_ptr<Graph> BuildTriluGraph(const std::string& name, const std::vector<int64_t>& x_dims,
        DataType x_dtype, Format x_format, bool has_k = false, int32_t k_val = 0, int64_t upper = 0,
        bool set_upper = true)
    {
        auto graph_builder = es::EsGraphBuilder(name.c_str());
        auto x = graph_builder.CreateInput(0, "x", x_dtype, x_format, x_dims);

        es::EsTensorHolder k_tensor_holder;
        if (has_k) {
            k_tensor_holder = graph_builder.CreateConst(std::vector<int32_t>{k_val}, std::vector<int64_t>{1});
        }

        GNode triluNode = es::CompliantNodeBuilder(graph_builder.GetCGraphBuilder()->GetGraph())
            .OpType("Trilu")
            .Name(graph_builder.GetCGraphBuilder()->GenerateNodeName("Trilu").GetString())
            .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                          {"k", es::CompliantNodeBuilder::kEsIrInputOptional, ""}})
            .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
            .IrDefAttrs({{"upper", es::CompliantNodeBuilder::kEsAttrOptional, "VT_INT", ge::es::CreateFrom(upper)},
                         {"diagonal", es::CompliantNodeBuilder::kEsAttrOptional, "VT_INT", ge::es::CreateFrom(static_cast<int64_t>(0))}})
            .InstanceOutputShape("y", x_dims)
            .InstanceOutputDataType("y", x_dtype)
            .InstanceOutputFormat("y", x_format)
            .Build();

        ge::es::AddEdgeAndUpdatePeerDesc(*graph_builder.GetCGraphBuilder()->GetGraph(),
                                         *x.GetProducer(), 0, triluNode, 0);

        if (has_k) {
            ge::es::AddEdgeAndUpdatePeerDesc(*graph_builder.GetCGraphBuilder()->GetGraph(),
                                             *k_tensor_holder.GetProducer(), 0, triluNode, 1);
        }

        TensorDesc yDesc;
        triluNode.GetOutputDesc(0, yDesc);
        yDesc.SetFormat(x_format);
        yDesc.SetShape(Shape(x_dims));
        yDesc.SetDataType(x_dtype);
        triluNode.UpdateOutputDesc(0, yDesc);

        auto yTensor = es::EsTensorHolder(
            graph_builder.GetCGraphBuilder()->GetTensorHolderFromNode(triluNode, 0));

        return graph_builder.BuildAndReset({yTensor});
    }
};

TEST_F(TriluFusionPassTest, trilu_fusion_test_upper_0_no_k)
{
    auto graph = BuildTriluGraph("trilu_fusion_test_upper_0_no_k", {10, 10}, DT_FLOAT16, FORMAT_ND, false, 0, 0);
    ASSERT_NE(graph, nullptr);

    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    bool findTrilu = false;
    bool findTril = false;
    bool findTriu = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Trilu") {
            findTrilu = true;
        }
        if (type == "Tril") {
            findTril = true;
        }
        if (type == "Triu") {
            findTriu = true;
        }
    }
    EXPECT_EQ(findTrilu, false);
    EXPECT_EQ(findTril, true);
    EXPECT_EQ(findTriu, false);
}

TEST_F(TriluFusionPassTest, trilu_fusion_test_upper_1_no_k)
{
    auto graph = BuildTriluGraph("trilu_fusion_test_upper_1_no_k", {10, 10}, DT_FLOAT16, FORMAT_ND, false, 0, 1);
    ASSERT_NE(graph, nullptr);

    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    bool findTrilu = false;
    bool findTril = false;
    bool findTriu = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Trilu") {
            findTrilu = true;
        }
        if (type == "Tril") {
            findTril = true;
        }
        if (type == "Triu") {
            findTriu = true;
        }
    }
    EXPECT_EQ(findTrilu, false);
    EXPECT_EQ(findTriu, true);
    EXPECT_EQ(findTril, false);
}

TEST_F(TriluFusionPassTest, trilu_fusion_test_with_k)
{
    auto graph = BuildTriluGraph("trilu_fusion_test_with_k", {10, 10}, DT_FLOAT16, FORMAT_ND, true, 0, 0);
    ASSERT_NE(graph, nullptr);

    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    bool findTrilu = false;
    bool findTril = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Trilu") {
            findTrilu = true;
        }
        if (type == "Tril") {
            findTril = true;
        }
    }
    EXPECT_EQ(findTrilu, false);
    EXPECT_EQ(findTril, true);
}

TEST_F(TriluFusionPassTest, trilu_fusion_test_fp32)
{
    auto graph = BuildTriluGraph("trilu_fusion_test_fp32", {10, 10}, DT_FLOAT, FORMAT_ND, false, 0, 0);
    ASSERT_NE(graph, nullptr);

    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
}

TEST_F(TriluFusionPassTest, trilu_fusion_test_upper_invalid)
{
    auto graph = BuildTriluGraph("trilu_fusion_test_upper_invalid", {10, 10}, DT_FLOAT, FORMAT_ND, false, 0, -1);
    ASSERT_NE(graph, nullptr);

    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(TriluFusionPassTest, trilu_fusion_test_pattern)
{
    ops::TriluFusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(TriluFusionPassTest, trilu_fusion_test_950)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto graph = BuildTriluGraph("trilu_fusion_test_950", {10, 10}, DT_FLOAT16, FORMAT_ND, false, 0, 1);
    ASSERT_NE(graph, nullptr);

    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    bool findTriu = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Triu") {
            findTriu = true;
        }
    }
    EXPECT_EQ(findTriu, true);
}