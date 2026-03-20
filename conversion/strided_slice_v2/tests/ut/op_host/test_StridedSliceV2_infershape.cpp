/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
* \file test_strided_slice_infershape.cpp
* \brief
*/

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"
#include <vector>

using namespace std;

class StridedSliceV2Infershape : public testing::Test {
protected:
   static void SetUpTestCase() {
       std::cout << "StridedSliceV2 SetUp" << std::endl;
   }

   static void TearDownTestCase() {
       std::cout << "StridedSliceV2 TearDown" << std::endl;
   }
};

TEST_F(StridedSliceV2Infershape, strided_slice_infershape_test1)
{
   vector<int64_t> beginValue = {0, 1, 2, 3, 4};
   vector<int64_t> endValue = {5, 5, 5, 5, 5};
   vector<int64_t> axeValue = {0, 1, 2, 3, 4};
   vector<int64_t> stridesValue = {1, 2, 1, 1, 1};
   gert::InfershapeContextPara infershapeContextPara(
       "StridedSliceV2",
       {
           {{{5, 6, 7, 8, 9}, {5, 6, 7, 8, 9}}, ge::DT_INT64, ge::FORMAT_ND},
           {{{5}, {5}}, ge::DT_INT64, ge::FORMAT_ND, true, beginValue.data()},
           {{{5}, {5}}, ge::DT_INT64, ge::FORMAT_ND, true, endValue.data()},
           {{{5}, {5}}, ge::DT_INT64, ge::FORMAT_ND, true, axeValue.data()},
           {{{5}, {5}}, ge::DT_INT64, ge::FORMAT_ND, true, stridesValue.data()},
       },
       {
           {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
       },
       {
           {"begin_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0b0010)},
           {"end_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0b0010)},
           {"ellipsis_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0b0100)},
           {"new_axis_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0b1101)},
           {"shrink_axis_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0b0111)},
       }
   );
   std::vector<std::vector<int64_t>> expectOutputShape = {{1}};
   ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(StridedSliceV2Infershape, strided_slice_infershape_test2)
{
    vector<int64_t> beginValue = {0, 1, 2, 3};
    vector<int64_t> endValue = {5, 5, 5, 5};
    vector<int64_t> axeValue = {0, -1};
    vector<int64_t> stridesValue = {1, 1, 1, 1};
    gert::InfershapeContextPara infershapeContextPara(
        "StridedSliceV2",
        {
            {{{5, 6, 7, 8, 9}, {5, 6, 7, 8, 9}}, ge::DT_INT64, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, beginValue.data()},
            {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, endValue.data()},
            {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, axeValue.data()},
            {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, stridesValue.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"begin_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0b0010)},
            {"end_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0b0010)},
            {"ellipsis_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0b0100)},
            {"new_axis_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0b1101)},
            {"shrink_axis_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(0b0111)},
        }
    );
    std::vector<std::vector<int64_t>> expectOutputShape = {{1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}