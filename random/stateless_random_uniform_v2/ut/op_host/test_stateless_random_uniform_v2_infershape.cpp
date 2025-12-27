/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2022. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class stateless_random_uniform_v2 : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "StatelessRandomUniformV2 SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "StatelessRandomUniformV2 TearDown" << std::endl;
  }
};

TEST_F(stateless_random_uniform_v2, stateless_random_uniform_v2_infershape_test1)
{
    vector<int64_t> keyValue = {2};
    vector<int64_t> counterValue = {8, 9};
    vector<int32_t> algValue = {1};
    gert::InfershapeContextPara infershapeContextPara("StatelessRandomUniformV2",
                                                      {
                                                        {{{32,512},{32,512}}, ge::DT_INT64, ge::FORMAT_ND},
                                                        {{{1},{1}}, ge::DT_INT64, ge::FORMAT_ND, true, keyValue.data()},
                                                        {{{1},{1}}, ge::DT_INT64, ge::FORMAT_ND, true, counterValue.data()},
                                                        {{{1},{1}}, ge::DT_INT32, ge::FORMAT_ND, true, algValue.data()},
                                                      },
                                                      {
                                                        {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {{32, 512}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
