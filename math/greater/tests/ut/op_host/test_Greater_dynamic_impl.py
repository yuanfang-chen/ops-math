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
ut_case = OpUT("Greater", "impl.dynamic.greater", "greater")

case1 = {"params": [{"shape": (-1,), "dtype": "uint8", "format": "ND", "ori_shape": (15, 32),"ori_format": "ND","range":[(1, 100)]}, #x
                    {"shape": (-1,), "dtype": "uint8", "format": "ND", "ori_shape": (15, 32),"ori_format": "ND","range":[(1, 100)]}, #h
                    {"shape": (-1,), "dtype": "uint8", "format": "ND", "ori_shape": (15, 32),"ori_format": "ND","range":[(1, 100)]},
                    ],
         "case_name": "Assign_1",
         "expect": "success",
         "support_expect": True}

case2 = {"params": [{"shape": (-1,), "dtype": "float16", "format": "ND", "ori_shape": (15, 32),"ori_format": "ND","range":[(1, 100)]}, #x
                    {"shape": (-1,), "dtype": "float16", "format": "ND", "ori_shape": (15, 32),"ori_format": "ND","range":[(1, 100)]}, #h
                    {"shape": (-1,), "dtype": "uint8", "format": "ND", "ori_shape": (15, 32),"ori_format": "ND","range":[(1, 100)]},
                    ],
         "case_name": "Assign_1",
         "expect": "success",
         "support_expect": True}
case3 = {"params": [{"shape": (-1,), "dtype": "float32", "format": "ND", "ori_shape": (15, 32),"ori_format": "ND","range":[(1, 100)]}, #x
                    {"shape": (-1,), "dtype": "float32", "format": "ND", "ori_shape": (15, 32),"ori_format": "ND","range":[(1, 100)]}, #h
                    {"shape": (-1,), "dtype": "uint8", "format": "ND", "ori_shape": (15, 32),"ori_format": "ND","range":[(1, 100)]},
                    ],
         "case_name": "Assign_1",
         "expect": "success",
         "support_expect": True}

case4 = {"params": [{"shape": (-2,), "dtype": "float32", "format": "ND", "ori_shape": (-2,),"ori_format": "ND","range":[(1, 100)]}, #x
                    {"shape": (-2,), "dtype": "float32", "format": "ND", "ori_shape": (-2,),"ori_format": "ND","range":[(1, 100)]}, #h
                    {"shape": (-2,), "dtype": "uint8", "format": "ND", "ori_shape": (-2,),"ori_format": "ND","range":[(1, 100)]},
                    ],
         "case_name": "greater_4",
         "expect": "success",
         "support_expect": True}

case5 = {"params": [{"shape": (-1,), "dtype": "int64", "format": "ND", "ori_shape": (15, 32),"ori_format": "ND","range":[(1, 100)]}, #x
                    {"shape": (-1,), "dtype": "int64", "format": "ND", "ori_shape": (15, 32),"ori_format": "ND","range":[(1, 100)]}, #h
                    {"shape": (-1,), "dtype": "int8", "format": "ND", "ori_shape": (15, 32),"ori_format": "ND","range":[(1, 100)]},
                    ],
         "case_name": "greater_5",
         "expect": "success",
         "support_expect": True}

ut_case.add_case(["Ascend910A","Ascend310P3"], case1)
ut_case.add_case(["Ascend910A","Ascend310P3"], case2)
ut_case.add_case(["Ascend910A","Ascend310P3"], case3)
ut_case.add_case(["Ascend910A","Ascend310P3"], case4)
ut_case.add_case(["Ascend910A","Ascend910B2"], case5)


def test_910b_b32(test_arg):
    from impl.dynamic.greater import greater
    from impl.util.platform_adapter import set_current_compile_soc_info
    from impl.util.platform_adapter import tbe_context

    set_current_compile_soc_info('Ascend910B2')
    with tbe_context.op_context.OpContext("dynamic"):
        greater({"shape": (1,), "format": "ND", "dtype": "int32", "ori_shape": (1,), "range": ((1, 1),),
                 "ori_format": "ND"},
                {"shape": (-1,), "format": "ND", "dtype": "int32", "ori_shape": (-1,), "range": ((2, 16),),
                 "ori_format": "ND"},
                {"shape": (-1,), "format": "ND", "dtype": "int32", "ori_shape": (-1,), "range": ((2, 16),),
                 "ori_format": "ND"})
ut_case.add_cust_test_func(test_func=test_910b_b32)

def test_035a_int8(test_arg):
    from impl.dynamic.greater import greater
    from impl.util.platform_adapter import set_current_compile_soc_info
    from impl.util.platform_adapter import tbe_context

    set_current_compile_soc_info('Ascend035A')
    with tbe_context.op_context.OpContext("dynamic"):
        greater({"shape": (2,8), "format": "ND", "dtype": "int8", "ori_shape": (2,8), "range":((1, 1),),
                 "ori_format": "ND"},
                {"shape": (2,8), "format": "ND", "dtype": "int8", "ori_shape": (2,8), "range":((2, 8),),
                 "ori_format": "ND"},
                {"shape": (2,8), "format": "ND", "dtype": "int8", "ori_shape": (2,8), "range":((2, 8),),
                 "ori_format": "ND"})
ut_case.add_cust_test_func(test_func=test_035a_int8)


if __name__ == '__main__':
    ut_case.run(["Ascend310P3", "Ascend910A","Ascend910B2","Ascend035A"])
