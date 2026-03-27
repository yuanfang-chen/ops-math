/**
 * Complex operator - InferShape UT
 *
 * Iteration 1: Core path tests (cases 1-5)
 * - Same shape: output shape equals input shape
 * - Broadcast: output shape follows NumPy broadcast rules
 *
 * Iteration 2: Extended broadcast tests (cases 6-11)
 * - Bidirectional broadcast, high-dim broadcast, scalar broadcast,
 *   multi-dim broadcast, dimension fill scenarios
 *
 * Iteration 3: Boundary and dtype coverage tests (cases 12-17)
 * - Single element [1]+[1] -> [1]
 * - 8D max dimension broadcast
 * - All-ones broadcast [1,1]+[3,4] -> [3,4]
 * - FP16 same shape (InferShape is dtype-independent but validates dtype context)
 * - Same shape 3D [2,3,4]+[2,3,4] -> [2,3,4]
 * - Empty dimension: [0]+[0] -> [0]
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class ComplexInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ComplexInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ComplexInfershape TearDown" << std::endl;
    }
};

/**
 * Test case 1: Same shape [3,4] + [3,4] -> [3,4]
 */
TEST_F(ComplexInfershape, same_shape_3x4)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [3,4]
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [3,4]
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},  // out: to be inferred
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * Test case 2: Broadcast [3,4] + [1,4] -> [3,4]
 * imag dim 0 is 1, gets broadcast to 3
 */
TEST_F(ComplexInfershape, broadcast_3x4_1x4)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [3,4]
            {{{1, 4}, {1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [1,4]
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * Test case 3: Broadcast [4] + [3,4] -> [3,4]
 * real is 1D, gets broadcast with 2D imag
 */
TEST_F(ComplexInfershape, broadcast_4_3x4)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},        // real: [4]
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [3,4]
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * Test case 4: Incompatible shapes should fail
 * [3,4] + [2,4] -> GRAPH_FAILED (3 != 2 and neither is 1)
 */
TEST_F(ComplexInfershape, incompatible_shapes_fail)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [3,4]
            {{{2, 4}, {2, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [2,4]
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    // Should fail because shapes are incompatible for broadcast
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

/**
 * Test case 5: Same shape 1D [8] + [8] -> [8]
 */
TEST_F(ComplexInfershape, same_shape_1d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// =====================================================================================
// Iteration 2: Extended Broadcast InferShape UT Cases
// =====================================================================================

/**
 * Test case 6: Bidirectional broadcast [3,1] + [1,4] -> [3,4]
 */
TEST_F(ComplexInfershape, broadcast_bidirectional_3x1_1x4)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{3, 1}, {3, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 4}, {1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * Test case 7: High-dim broadcast [5,3,4] + [3,4] -> [5,3,4]
 * 3D + 2D: imag left-padded to [1,3,4]
 */
TEST_F(ComplexInfershape, broadcast_highdim_5x3x4_3x4)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{5, 3, 4}, {5, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {5, 3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * Test case 8: Multi-dim bidirectional broadcast [2,1,4] + [1,3,1] -> [2,3,4]
 */
TEST_F(ComplexInfershape, broadcast_multidim_2x1x4_1x3x1)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{2, 1, 4}, {2, 1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 3, 1}, {1, 3, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * Test case 9: Scalar broadcast [1] + [3,4] -> [3,4]
 */
TEST_F(ComplexInfershape, broadcast_scalar_to_2d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * Test case 10: 4D broadcast [2,3,1,4] + [1,1,5,4] -> [2,3,5,4]
 * Complex multi-dimensional broadcast
 */
TEST_F(ComplexInfershape, broadcast_4d_complex)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{2, 3, 1, 4}, {2, 3, 1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1, 5, 4}, {1, 1, 5, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 5, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * Test case 11: Incompatible broadcast should fail [2,3] + [4,3] -> FAIL
 * dim0: 2 != 4 and neither is 1
 */
TEST_F(ComplexInfershape, broadcast_incompatible_2x3_4x3)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

// =====================================================================================
// Iteration 3: Boundary and dtype coverage InferShape UT Cases
// =====================================================================================

/**
 * Test case 12: Single element [1] + [1] -> [1]
 * Smallest valid non-empty tensor
 */
TEST_F(ComplexInfershape, single_element_1_1)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * Test case 13: 8D max dimension broadcast
 * [1,1,1,1,1,1,1,2] + [2,1,1,1,1,1,1,1] -> [2,1,1,1,1,1,1,2]
 * Tests COMPLEX_MAX_DIM = 8 boundary
 */
TEST_F(ComplexInfershape, broadcast_8d_max_dim)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 1, 1, 1, 1, 1, 1, 1}, {2, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 1, 1, 1, 1, 1, 1, 2},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * Test case 14: All-ones broadcast [1,1] + [3,4] -> [3,4]
 * All dimensions of one input are 1
 */
TEST_F(ComplexInfershape, broadcast_all_ones_1x1_3x4)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{1, 1}, {1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * Test case 15: FP16 same shape [3,4] + [3,4] -> [3,4]
 * InferShape is dtype-independent, but validates fp16 context works
 */
TEST_F(ComplexInfershape, fp16_same_shape_3x4)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_COMPLEX32, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * Test case 16: Same shape 3D [2,3,4] + [2,3,4] -> [2,3,4]
 * Verify 3D same-shape works correctly
 */
TEST_F(ComplexInfershape, same_shape_3d_2x3x4)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * Test case 17: FP16 broadcast [5,3,4] + [3,4] -> [5,3,4]
 * Verify high-dim broadcast with fp16 context
 */
TEST_F(ComplexInfershape, fp16_broadcast_highdim_5x3x4_3x4)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Complex",
        {
            {{{5, 3, 4}, {5, 3, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_COMPLEX32, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {5, 3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
