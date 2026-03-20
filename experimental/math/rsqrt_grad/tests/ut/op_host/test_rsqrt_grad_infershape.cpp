#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class RsqrtGradInfershapeTest : public testing::Test {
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
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {16, 32, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
};

