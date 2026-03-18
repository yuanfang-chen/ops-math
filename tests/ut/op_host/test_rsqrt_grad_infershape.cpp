#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class RsqrtGradInfershape : public testing::Test {
    protected:
        static void SetUpTestCase()
        {
            std::cout << "RsqrtGradInfershape SetUp" << std::endl;
        }
    
        static void TearDownTestCase()
        {
            std::cout << "RsqrtGradInfershape TearDown" << std::endl;
        }
    };

TEST_F(RsqrtGradInfershapeTest, rsqrt_grad_infershape_test_int8)
{
    // 1. 构造用例上下文
    gert::InfershapeContextPara infershapeContextPara(
        "RsqrtGrad",
        {
            {{{2, 3}, {2, 3}}, ge::DT_INT8, ge::FORMAT_ND},  // input tensor1 (y)
            {{{2, 3}, {2, 3}}, ge::DT_INT8, ge::FORMAT_ND},  // input tensor2 (dy)
        },
        {
            {{{}, {}}, ge::DT_INT8, ge::FORMAT_ND},  // output tensor (z)
        }
    );
    // 2. 设定预期结果
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3},
    };
    // 3. 调用接口执行用例
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(RsqrtGradInfershapeTest, rsqrt_grad_infershape_test_int32_dynamic)
{
    // 1. 构造用例上下文
    gert::InfershapeContextPara infershapeContextPara(
        "RsqrtGrad",
        {
            {{{4, -1, 6}, {4, -1, 6}}, ge::DT_INT32, ge::FORMAT_ND},  // input tensor1 (y)
            {{{4, -1, 6}, {4, -1, 6}}, ge::DT_INT32, ge::FORMAT_ND},  // input tensor2 (dy)
        },
        {
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},  // output tensor (z)
        }
    );
    // 2. 设定预期结果
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {4, -1, 6},
    };
    // 3. 调用接口执行用例
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(RsqrtGradInfershapeTest, rsqrt_grad_infershape_test_float)
{
    // 1. 构造用例上下文
    gert::InfershapeContextPara infershapeContextPara(
        "RsqrtGrad",
        {
            {{{16, 32, 64}, {16, 32, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},  // input tensor1 (y)
            {{{16, 32, 64}, {16, 32, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},  // input tensor2 (dy)
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // output tensor (z)
        }
    );
    // 2. 设定预期结果
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {16, 32, 64},
    };
    // 3. 调用接口执行用例
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(RsqrtGradInfershapeTest, rsqrt_grad_infershape_test_float16_unknown_rank)
{
    // 1. 构造用例上下文
    gert::InfershapeContextPara infershapeContextPara(
        "RsqrtGrad",
        {
            {{{-2}, {-2}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // input tensor1 (y)
            {{{-2}, {-2}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // input tensor2 (dy)
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // output tensor (z)
        }
    );
    // 2. 设定预期结果
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-2},
    };
    // 3. 调用接口执行用例
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(RsqrtGradInfershapeTest, rsqrt_grad_infershape_test_bfloat16)
{
    // 1. 构造用例上下文
    gert::InfershapeContextPara infershapeContextPara(
        "RsqrtGrad",
        {
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},  // input tensor1 (y)
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},  // input tensor2 (dy)
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},  // output tensor (z)
        }
    );
    // 2. 设定预期结果
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1024},
    };
    // 3. 调用接口执行用例
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}