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
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "es_math_ops.h"
#include "../../../op_graph/fusion_pass/trilu_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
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
        platformInfo.str_info.short_soc_version = "Ascend910";
        optiCompilationInfo.soc_version = "Ascend910";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }

    void SetUp() override
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910";
        optiCompilationInfo.soc_version = "Ascend910";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }
};

TEST_F(TriluFusionPassTest, trilu_fusion_float_success)
{
    std::vector<int64_t> dims_x{10, 10};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("trilu_fusion_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, shape_x.GetDims());
    auto trilu_output = es::Trilu(x, 0, 0);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({trilu_output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_trilu_test1");
    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_trilu_test1");

    bool findTril = false;
    bool findTriu = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Tril") {
            findTril = true;
        }
        if (type == "Triu") {
            findTriu = true;
        }
    }
    EXPECT_EQ(findTril || findTriu, true);
}

TEST_F(TriluFusionPassTest, trilu_fusion_float16_success)
{
    std::vector<int64_t> dims_x{10, 10};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("trilu_fusion_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, shape_x.GetDims());
    auto trilu_output = es::Trilu(x, 0, 0);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT16);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({trilu_output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_trilu_test2");
    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_trilu_test2");

    bool findTril = false;
    bool findTriu = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Tril") {
            findTril = true;
        }
        if (type == "Triu") {
            findTriu = true;
        }
    }
    EXPECT_EQ(findTril || findTriu, true);
}

TEST_F(TriluFusionPassTest, trilu_fusion_upper_1_success)
{
    std::vector<int64_t> dims_x{10, 10};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("trilu_fusion_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, shape_x.GetDims());
    auto trilu_output = es::Trilu(x, 0, 1);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({trilu_output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_trilu_test3");
    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_trilu_test3");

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

TEST_F(TriluFusionPassTest, trilu_fusion_upper_0_success)
{
    std::vector<int64_t> dims_x{10, 10};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("trilu_fusion_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, shape_x.GetDims());
    auto trilu_output = es::Trilu(x, 0, 0);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({trilu_output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_trilu_test4");
    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_trilu_test4");

    bool findTril = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Tril") {
            findTril = true;
        }
    }
    EXPECT_EQ(findTril, true);
}

TEST_F(TriluFusionPassTest, trilu_fusion_with_diagonal_success)
{
    std::vector<int64_t> dims_x{10, 10};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("trilu_fusion_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, shape_x.GetDims());
    auto k = es::CreateScalarInt32(1);
    auto trilu_output = es::Trilu(x, k, 0);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({trilu_output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_trilu_test5");
    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_trilu_test5");

    bool findTril = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Tril") {
            findTril = true;
        }
    }
    EXPECT_EQ(findTril, true);
}

TEST_F(TriluFusionPassTest, trilu_fusion_310b_success)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend310B";
    optiCompilationInfo.soc_version = "Ascend310B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend310B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dims_x{10, 10};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("trilu_fusion_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, shape_x.GetDims());
    auto trilu_output = es::Trilu(x, 0, 0);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({trilu_output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_trilu_test6");
    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_trilu_test6");

    bool findTril = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Tril") {
            findTril = true;
        }
    }
    EXPECT_EQ(findTril, true);
}

TEST_F(TriluFusionPassTest, trilu_fusion_310p_success)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend310P";
    optiCompilationInfo.soc_version = "Ascend310P";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend310P"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dims_x{10, 10};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("trilu_fusion_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, shape_x.GetDims());
    auto trilu_output = es::Trilu(x, 0, 0);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({trilu_output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_trilu_test7");
    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_trilu_test7");

    bool findTril = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Tril") {
            findTril = true;
        }
    }
    EXPECT_EQ(findTril, true);
}

TEST_F(TriluFusionPassTest, trilu_fusion_unsupported_platform_fail)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910_93";
    optiCompilationInfo.soc_version = "Ascend910_93";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dims_x{10, 10};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("trilu_fusion_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, shape_x.GetDims());
    auto trilu_output = es::Trilu(x, 0, 0);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({trilu_output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_trilu_test8");
    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_trilu_test8");
}

TEST_F(TriluFusionPassTest, trilu_fusion_invalid_upper_fail)
{
    std::vector<int64_t> dims_x{10, 10};
    Shape shape_x(dims_x);

    auto graph_builder = es::EsGraphBuilder("trilu_fusion_test");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, shape_x.GetDims());
    auto trilu_output = es::Trilu(x, 0, 2);

    TensorDesc x_output_desc;
    x.GetProducer()->GetOutputDesc(0, x_output_desc);
    x_output_desc.SetDataType(DT_FLOAT);
    x_output_desc.SetShape(shape_x);
    x.GetProducer()->UpdateOutputDesc(0, x_output_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({trilu_output});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_trilu_test9");
    CustomPassContext pass_context;
    ops::TriluFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_trilu_test9");
}

TEST_F(TriluFusionPassTest, trilu_fusion_pattern_test)
{
    ops::TriluFusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}