#include <vector>
#include <gtest/gtest.h>
#include "graph/utils/type_utils.h"
#include "graph/debug/ge_op_types.h"
#include "../../../op_host/tile_custom_def.cpp"
#include "../../../op_host/tile_custom_infershape.cpp"

using namespace std;

class TileCustomInferShape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "TileCustomInferShape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "TileCustomInferShape TearDown" << std::endl;
    }
};

// 正常推导：input (1,3,8,8)，multiples=(1,1,2,2) -> output (1,3,16,16)
TEST_F(TileCustomInferShape, infer_nchw_1_3_8_8_m_1_1_2_2_ok)
{
    ge::Operator op("tile_custom", "TileCustom");

    ge::TensorDesc xDesc(ge::Shape({1, 3, 8, 8}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    op.SetInputDesc("x", xDesc);

    std::vector<int64_t> multiples = {1, 1, 2, 2};
    (void)op.SetAttr("multiples", multiples);

    ge::TensorDesc yDesc;
    ge::graphStatus ret = op::TileCustomInferShape(op, yDesc);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

    auto outShape = yDesc.GetShape().GetDims();
    std::vector<int64_t> expectShape = {1, 3, 16, 16};
    EXPECT_EQ(outShape, expectShape);
}

// // 错误场景test：multiples 维度不匹配
// TEST_F(TileCustomInferShape, infer_failed_multiples_rank_mismatch)
// {
//     ge::Operator op("tile_custom", "TileCustom");

//     ge::TensorDesc xDesc(ge::Shape({1, 3, 8, 8}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
//     op.SetInputDesc("x", xDesc);

//     std::vector<int64_t> multiples = {1, 2, 2};
//     (void)op.SetAttr("multiples", multiples);

//     ge::TensorDesc yDesc;
//     ge::graphStatus ret = op::TileCustomInferShape(op, yDesc);
//     EXPECT_NE(ret, ge::GRAPH_SUCCESS);
// }
