/**
 * \file test_log_add_exp_infershape.cpp
 * \brief LogAddExp InferShape UT tests - Iteration 1
 *
 * Covers:
 *   - Non-broadcast path: output shape = input x shape
 *   - Various dimensionalities (1D, 2D, 3D, 4D)
 *   - Dynamic shapes (with -1 dims)
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class LogAddExpInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "LogAddExpInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "LogAddExpInfershape TearDown" << std::endl;
    }
};

// ============================================================================
// Success Cases: output shape = input x shape (non-broadcast)
// ============================================================================

// Test 1: Basic 2D shape
TEST_F(LogAddExpInfershape, basic_2d_shape)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {8, 16},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 2: 1D shape
TEST_F(LogAddExpInfershape, basic_1d_shape)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {256},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 3: 4D shape
TEST_F(LogAddExpInfershape, basic_4d_shape)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 4: Dynamic shape with -1 dimensions
TEST_F(LogAddExpInfershape, dynamic_shape)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{1, -1, -1, 64}, {1, -1, -1, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, -1, -1, 64}, {1, -1, -1, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, -1, -1, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 5: Large shape
TEST_F(LogAddExpInfershape, large_shape)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1024, 1024},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 6: fp16 dtype (infershape should work for any supported dtype)
TEST_F(LogAddExpInfershape, fp16_dtype)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {4, 8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 7: 3D shape
TEST_F(LogAddExpInfershape, basic_3d_shape)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{8, 16, 32}, {8, 16, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8, 16, 32}, {8, 16, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {8, 16, 32},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ============================================================================
// Iteration 3: Broadcast Scenarios
// ============================================================================

// Test 8: Broadcast - scalar + 1D
TEST_F(LogAddExpInfershape, broadcast_scalar_1d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 9: Broadcast - 1D + 2D
TEST_F(LogAddExpInfershape, broadcast_1d_2d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {4, 8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 10: Broadcast - 2D + 3D
TEST_F(LogAddExpInfershape, broadcast_2d_3d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 4, 8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 11: Broadcast - size-1 dimension
TEST_F(LogAddExpInfershape, broadcast_size1_dim)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{4, 1}, {4, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {4, 8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 12: Broadcast - both inputs broadcast
TEST_F(LogAddExpInfershape, broadcast_both_inputs)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{4, 1}, {4, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 8}, {1, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {4, 8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 13: Broadcast - 1D + 3D
TEST_F(LogAddExpInfershape, broadcast_1d_3d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 4, 8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 14: Broadcast - scalar + 3D
TEST_F(LogAddExpInfershape, broadcast_scalar_3d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 4, 8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 15: Broadcast - multiple size-1 dimensions
TEST_F(LogAddExpInfershape, broadcast_multiple_size1)
{
    gert::InfershapeContextPara infershapeContextPara(
        "LogAddExp",
        {
            {{{1, 4, 1}, {1, 4, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 1, 8}, {2, 1, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 4, 8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
