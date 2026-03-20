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

// FLOAT16 (FP16)，对齐之前的 {-2} 未知秩，这里实例化为一个二维矩阵 {128, 128}
TEST_F(RsqrtGradTiling, ascend9101_test_tiling_fp16_004)
{
    optiling::RsqrtGradCompileInfo compileInfo; 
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
    
    // 1. 预期 Workspace (16MB)
    std::vector<size_t> expectWorkspaces = {16777216}; 

    // 注意：末尾要留一个空格，确保字符串完全匹配
    string expectTilingData = "256 256 256 256 0 10912 1 1 "; 

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

