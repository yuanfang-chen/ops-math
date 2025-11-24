#include <vector>
#include <array>
#include "gtest/gtest.h"

#include "opdev/platform.h"
#include "aclnn_repeat.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_tile_repeat_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "l2_tile_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "l2_tile_test TearDown" << endl;
    }
};


TEST_F(l2_tile_repeat_test, case_01_float32_basic)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B3);


    auto selfDesc = TensorDesc({1, 3, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW)
                        .Value(vector<float>{-1.0f, 2.0f, 3.0f, 4.0f,
                                             5.0f, 6.0f, 7.0f, 8.0f,
                                             9.0f, 10.0f, 11.0f, 12.0f});


    std::array<int64_t, 4> repeatsArr = {1, 1, 2, 2};
    aclIntArray repeats;
    repeats.size = repeatsArr.size();
    repeats.data = repeatsArr.data();


    auto outDesc = TensorDesc({1, 3, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCHW);


    auto ut = OP_API_UT(aclnnRepeat, INPUT(selfDesc, &repeats), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(ret, ACLNN_SUCCESS);


    ret = ut.TestPrecision();
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}

TEST_F(l2_tile_repeat_test, case_02_float16_basic)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B3);

    auto selfDesc = TensorDesc({1, 1, 2, 2}, ACL_FLOAT16, ACL_FORMAT_NCHW)
                        .Value(vector<double>{-1.0, 0.5, 1.0, 2.0});
    std::array<int64_t, 4> repeatsArr = {1, 1, 2, 2};
    aclIntArray repeats;
    repeats.size = repeatsArr.size();
    repeats.data = repeatsArr.data();

    auto outDesc = TensorDesc({1, 1, 4, 4}, ACL_FLOAT16, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnRepeat, INPUT(selfDesc, &repeats), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(ret, ACLNN_SUCCESS);

    ret = ut.TestPrecision();
    EXPECT_EQ(ret, ACLNN_SUCCESS);
}
