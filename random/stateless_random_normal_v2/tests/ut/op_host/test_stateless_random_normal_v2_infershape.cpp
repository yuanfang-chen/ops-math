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

class stateless_drop_out_gen_mask : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "StatelessDropOutGenMask SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "StatelessDropOutGenMask TearDown" << std::endl;
  }
};

TEST_F(stateless_drop_out_gen_mask, stateless_drop_out_gen_mask_infershape_test1)
{
    gert::InfershapeContextPara infershapeContextPara("StatelessDropOutGenMask",
                                                      {
                                                        {{{ 2 }, { 2 } }, ge::DT_INT64, ge::FORMAT_ND},
                                                        {{{ 1 }, { 1 } }, ge::DT_FLOAT, ge::FORMAT_ND},
                                                        {{{ 1 }, { 1 } }, ge::DT_INT64, ge::FORMAT_ND},
                                                        {{{ 1 }, { 1 } }, ge::DT_INT64, ge::FORMAT_ND},
                                                        {{{ 1 }, { 1 } }, ge::DT_INT64, ge::FORMAT_ND},
                                                      },
                                                      {
                                                        {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {{ 2 }};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(stateless_drop_out_gen_mask, stateless_drop_out_gen_mask_infershape_test2)
{
    gert::InfershapeContextPara infershapeContextPara("StatelessDropOutGenMask",
                                                      {
                                                        {{{ 3 }, { 3 } }, ge::DT_INT64, ge::FORMAT_ND},
                                                        {{{ 1 }, { 1 } }, ge::DT_FLOAT, ge::FORMAT_ND},
                                                        {{{ 1 }, { 1 } }, ge::DT_INT64, ge::FORMAT_ND},
                                                        {{{ 1 }, { 1 } }, ge::DT_INT64, ge::FORMAT_ND},
                                                        {{{ 1 }, { 1 } }, ge::DT_INT64, ge::FORMAT_ND},
                                                      },
                                                      {
                                                        {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {{ 4 }};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
