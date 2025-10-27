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

from op_test_frame.ut import BroadcastOpUT
import numpy as np
from op_test_frame.common import precision_info
ut_case = BroadcastOpUT("InvGrad", None, None)


# ============ auto gen ["Ascend910"] test cases start ===============
ut_case.add_broadcast_case_simple(["Ascend910"], ["float16", "float32", "int32", "int8"], (1,), (1,))
ut_case.add_broadcast_case_simple(["Ascend910"], ["float16", "float32", "int32", "int8"], (1, 1), (1, 1))
ut_case.add_broadcast_case_simple(["Ascend910"], ["float16", "float32", "int32", "int8"], (16, 32), (16, 32))
ut_case.add_broadcast_case_simple(["Ascend910"], ["float16", "float32", "int32", "int8"], (16, 2, 32), (16, 2, 32))
ut_case.add_broadcast_case_simple(["Ascend910"], ["float16", "float32", "int32", "int8"], 
                                    (16, 2, 4, 32), (16, 2, 4, 32))
ut_case.add_broadcast_case_simple(["Ascend910"], ["float16", "float32", "int32", "int8"], (512, 1024), (512, 1024))
ut_case.add_broadcast_case_simple(["Ascend910"], ["float16", "float32", "int32", "int8"], (2, 1024), (2, 1024))
ut_case.add_broadcast_case_simple(["Ascend910"], ["float16", "float32", "int32", "int8"], (4096, 1024), (4096, 1024))
ut_case.add_broadcast_case_simple(["Ascend910"], ["float16", "float32", "int32", "int8"], 
                                    (32, 128, 1024), (32, 128, 1024))
ut_case.add_broadcast_case_simple(["Ascend910"], ["float16", "float32", "int32", "int8"], (100, 100), (100, 100))
ut_case.add_broadcast_case_simple(["Ascend910"], ["float16", "float32", "int32", "int8"], 
                                    (1024, 1024, 256), (1024, 1024, 256))
ut_case.add_broadcast_case_simple(["Ascend910"], ["float16", "float32", "int32", "int8"], (11, 33), (11, 33))
ut_case.add_broadcast_case_simple(["Ascend910"], ["float16", "float32", "int32", "int8"], (10, 12), (10, 11), 
                                    expect=RuntimeError)
ut_case.add_broadcast_case_simple(["Ascend910"], ["float16", "float32", "int32", "int8"], (10, 13), (10, 11, 12), 
                                    expect=RuntimeError)

# ============ auto gen ["Ascend910"] test cases end =================


def calc_expect_func(y, dy, z):
    dtype = y['dtype']
    input_y = y['value']
    const_res = input_y * (-1.0)
    res = input_y*const_res*dy['value']
    return res

ut_case.add_precision_case("Ascend910", {"params": [
        {"shape": (100, 100), "dtype": "float32", "format": "ND", "ori_shape": (100, 100), 
        "ori_format": "ND", "param_type": "input"}, 
        {"shape": (100, 100), "dtype": "float32", "format": "ND", "ori_shape": (100, 100), 
        "ori_format": "ND", "param_type": "input"}, 
        {"shape": (100, 100), "dtype": "float32", "format": "ND", "ori_shape": (100, 100), 
        "ori_format": "ND", "param_type": "output"}], 
        "calc_expect_func": calc_expect_func, 
        "precision_standard": precision_info.PrecisionStandard(0.001, 0.001)
    })
ut_case.add_precision_case("Ascend910", {"params": [
        {"shape": (32, 128), "dtype": "float32", "format": "ND", "ori_shape": (32, 128), 
            "ori_format": "ND", "param_type": "input"}, 
        {"shape": (32, 128), "dtype": "float32", "format": "ND", "ori_shape": (32, 128), 
            "ori_format": "ND", "param_type": "input"}, 
        {"shape": (32, 128), "dtype": "float32", "format": "ND", "ori_shape": (32, 128), 
            "ori_format": "ND", "param_type": "output"}], 
        "calc_expect_func": calc_expect_func, 
        "precision_standard": precision_info.PrecisionStandard(0.001, 0.001)
    })
