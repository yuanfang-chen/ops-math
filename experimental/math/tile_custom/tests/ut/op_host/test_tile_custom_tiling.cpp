#include <iostream>
#include <gtest/gtest.h>
#include "../../../op_host/tile_custom_tiling.h"
#include "../../../op_kernel/tile_custom_tiling_data.h"
#include "tiling_context_faker.h"

using namespace std;

class TileCustomTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "TileCustomTiling SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "TileCustomTiling TearDown" << endl;
    }
};

// 正常场景：NCHW = (1,3,8,8)，multiples = (1,1,2,2)
TEST_F(TileCustomTiling, ascend910b3_tiling_nchw_1_3_8_8_m_1_1_2_2_ok)
{
    TileCustomCompileInfo compileInfo = {8, 8};

    gert::TilingContextPara tilingContextPara(
        "TileCustom",
        {
            {{{1, 3, 8, 8}, {1, 3, 8, 8}}, ge::DT_FLOAT16, ge::FORMAT_NCHW},
        },
        {
            {{{1, 3, 16, 16}, {1, 3, 16, 16}}, ge::DT_FLOAT16, ge::FORMAT_NCHW},
        },
        &compileInfo);

    // std::vector<int32_t> expectTilingKey = {};      // 不校验 key
    // std::string expectTilingData = "";              // 不校验具体 data
    // std::vector<size_t> expectWorkspaces = {0};     // workspaceSizes[0] = 0

    // ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS,
                    // expectTilingKey, expectTilingData, expectWorkspaces);
    ExecuteTestCase(tilingContextPara);
}

// shape 不一致场景，期望 tiling 失败
TEST_F(TileCustomTiling, ascend910b3_tiling_failed_shape_mismatch)
{
    TileCustomCompileInfo compileInfo = {8, 8};

    gert::TilingContextPara tilingContextPara(
        "TileCustom",
        {
            {{{1, 3, 8, 8}, {1, 3, 8, 8}}, ge::DT_FLOAT16, ge::FORMAT_NCHW},
        },
        {
            {{{1, 3, 15, 16}, {1, 3, 15, 16}}, ge::DT_FLOAT16, ge::FORMAT_NCHW},
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}
