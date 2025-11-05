#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify it.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
from op_test_frame.ut import OpUT

ut_case = OpUT("Less", "impl.dynamic.less", "less")


def gen_dynamic_less_case(shape_x, shape_y, range_x, range_y, dtype_val,
                          kernel_name_val, expect):
    return {"params": [
        {"ori_shape": shape_x, "shape": shape_x, "ori_format": "ND",
         "format": "ND", "dtype": dtype_val, "range": range_x},
        {"ori_shape": shape_y, "shape": shape_y, "ori_format": "ND",
         "format": "ND", "dtype": dtype_val, "range": range_y},
        {"ori_shape": shape_y, "shape": shape_y, "ori_format": "ND",
         "format": "ND", "dtype": dtype_val, "range": range_y}],
        "case_name": kernel_name_val, "expect": expect, "format_expect": [],
        "support_expect": True}


ut_case.add_case("all",
                 gen_dynamic_less_case((-1,), (1,), ((2, 16),), ((1, 1),),
                                        "float16", "dynamic_less_fp16_ND",
                                        "success"))

ut_case.add_case("all",
                 gen_dynamic_less_case((-2,), (-2,), ((2, 16),), ((1, 1),),
                                        "float16", "dynamic_less_rank_ND",
                                        "success"))

ut_case.add_case(["Ascend310P", "Ascend610", "Ascend615", "Ascend910", "Ascend910B", "Ascend910_93"],
                 gen_dynamic_less_case((-1,), (1,), ((2, 16),), ((1, 1),),
                                        "int64", "dynamic_less_int64_ND",
                                        "success"))

ut_case.add_case(["Ascend910B1", "Ascend910B2", "Ascend910B3", "Ascend910B4"],
                 gen_dynamic_less_case((-2, ), (-2, ), ((2, 16), ), ((1, 1), ), "bfloat16", "dynamic_less_rank_ND",
                                       "success"))


def test_910b_b32(test_arg):
    from impl.dynamic.less import less
    from impl.util.platform_adapter import set_current_compile_soc_info
    from impl.util.platform_adapter import tbe_context

    set_current_compile_soc_info('Ascend910B2')
    with tbe_context.op_context.OpContext("dynamic"):
        less({"shape": (1,), "format": "ND", "dtype": "int32", "ori_shape": (1,), "range": ((1, 1),),
              "ori_format": "ND"},
             {"shape": (-1,), "format": "ND", "dtype": "int32", "ori_shape": (-1,), "range": ((2, 16),),
              "ori_format": "ND"},
             {"shape": (-1,), "format": "ND", "dtype": "int32", "ori_shape": (-1,), "range": ((2, 16),),
              "ori_format": "ND"})
ut_case.add_cust_test_func(test_func=test_910b_b32)


if __name__ == '__main__':
    ut_case.run("Ascend910A")
