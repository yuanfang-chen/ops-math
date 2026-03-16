#include <iostream>
#include <gtest/gtest.h>
// 请将这里的头文件替换为你 RsqrtGrad 实际的头文件路径
#include "rsqrt_grad_tiling.h" 
#include "../../../op_kernel/rsqrt_grad_tiling_data.h"
#include "../../../op_kernel/rsqrt_grad_tiling_key.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace optiling;

class RsqrtGradTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "RsqrtGradTiling SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "RsqrtGradTiling TearDown " << endl;
    }
};

// 测试 1：INT8，对齐之前 Infershape 的 {2, 3}
TEST_F(RsqrtGradTiling, ascend9101_test_tiling_int8_001)
{
    // 假设 RsqrtGradCompileInfo 结构与 Sqrt 类似
    optiling::RsqrtGradCompileInfo compileInfo = {64, 262144, true}; 
    gert::TilingContextPara tilingContextPara(
        "RsqrtGrad",
        {
            // RsqrtGrad 必须有两个输入 y 和 dy
            {{{2, 3}, {2, 3}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{2, 3}, {2, 3}}, ge::DT_INT8, ge::FORMAT_ND},
        },
        {
            {{{2, 3}, {2, 3}}, ge::DT_INT8, ge::FORMAT_ND},
        },
        &compileInfo);
    
    uint64_t expectTilingKey = 0;
    // ⚠️ 这里的期望数据需要你运行后根据实际算出的 TilingData 替换
    string expectTilingData = "6 1 6 0 0 0 0 0 "; 
    std::vector<size_t> expectWorkspaces = {0}; // RsqrtGrad 一般不需要 Workspace，除非你有特殊设计
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 测试 2：INT32，对齐之前的 {4, -1, 6}，这里将 -1 实例化为 16
TEST_F(RsqrtGradTiling, ascend9101_test_tiling_int32_002)
{
    optiling::RsqrtGradCompileInfo compileInfo = {64, 262144, true};
    gert::TilingContextPara tilingContextPara(
        "RsqrtGrad",
        {
            {{{4, 16, 6}, {4, 16, 6}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4, 16, 6}, {4, 16, 6}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{4, 16, 6}, {4, 16, 6}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        &compileInfo);
    
    uint64_t expectTilingKey = 0;
    string expectTilingData = "384 1 384 0 0 0 0 0 "; // 占位字符串
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 测试 3：FLOAT (FP32)，对齐之前的 {16, 32, 64}
TEST_F(RsqrtGradTiling, ascend9101_test_tiling_fp32_003)
{
    optiling::RsqrtGradCompileInfo compileInfo = {64, 262144, true};
    gert::TilingContextPara tilingContextPara(
        "RsqrtGrad",
        {
            {{{16, 32, 64}, {16, 32, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 32, 64}, {16, 32, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{16, 32, 64}, {16, 32, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    
    uint64_t expectTilingKey = 0;
    string expectTilingData = "32768 64 512 0 0 0 0 0 "; // 占位字符串
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 测试 4：FLOAT16 (FP16)，对齐之前的 {-2} 未知秩，这里实例化为一个二维矩阵 {128, 128}
TEST_F(RsqrtGradTiling, ascend9101_test_tiling_fp16_004)
{
    optiling::RsqrtGradCompileInfo compileInfo = {64, 262144, true};
    gert::TilingContextPara tilingContextPara(
        "RsqrtGrad",
        {
            {{{128, 128}, {128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{128, 128}, {128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{128, 128}, {128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);
    
    uint64_t expectTilingKey = 0;
    string expectTilingData = "16384 16 1024 0 0 0 0 0 "; // 占位字符串
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 测试 5：BFLOAT16 (BF16)，对齐之前的 {1024}
TEST_F(RsqrtGradTiling, ascend9101_test_tiling_bf16_005)
{
    optiling::RsqrtGradCompileInfo compileInfo = {64, 262144, true};
    gert::TilingContextPara tilingContextPara(
        "RsqrtGrad",
        {
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        &compileInfo);
    
    uint64_t expectTilingKey = 0;
    string expectTilingData = "1024 1 1024 0 0 0 0 0 "; // 占位字符串
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}