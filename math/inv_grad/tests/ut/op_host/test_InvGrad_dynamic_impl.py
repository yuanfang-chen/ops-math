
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
ut_case = OpUT("InvGrad", "impl.dynamic.inv_grad", "inv_grad")

case1 = {"params": [{"shape": (-1,), "dtype": "int8", "format": "ND", "ori_shape": (15, 32), 
                     "ori_format": "ND", "range": [(1, 100)]}, 
                    {"shape": (-1,), "dtype": "int8", "format": "ND", "ori_shape": (15, 32), 
                     "ori_format": "ND", "range": [(1, 100)]}, 
                    {"shape": (-1,), "dtype": "int8", "format": "ND", "ori_shape": (15, 32), 
                     "ori_format": "ND", "range": [(1, 100)]}, 
                    ], 
         "case_name": "inv_grad_1", 
         "expect": "success", 
         "support_expect": True}

case2 = {"params": [{"shape": (-1,), "dtype": "float16", "format": "ND", "ori_shape": (15, 32), 
                     "ori_format": "ND", "range": [(1, 100)]}, 
                    {"shape": (-1,), "dtype": "float16", "format": "ND", "ori_shape": (15, 32), 
                     "ori_format": "ND", "range": [(1, 100)]}, 
                    {"shape": (-1,), "dtype": "float16", "format": "ND", "ori_shape": (15, 32),
                     "ori_format": "ND", "range": [(1, 100)]}, 
                    ], 
         "case_name": "inv_grad_2", 
         "expect": "success", 
         "support_expect": True}

case3 = {"params": [{"shape": (-1,), "dtype": "int32", "format": "ND", "ori_shape": (15, 32), 
                     "ori_format": "ND", "range": [(1, 100)]}, 
                    {"shape": (-1,), "dtype": "int32", "format": "ND", "ori_shape": (15, 32), 
                     "ori_format": "ND", "range": [(1, 100)]}, 
                    {"shape": (-1,), "dtype": "int32", "format": "ND", "ori_shape": (15, 32), 
                     "ori_format": "ND", "range": [(1, 100)]}, 
                    ], 
         "case_name": "inv_grad_2", 
         "expect": "success", 
         "support_expect": True}

case4 = {"params": [{"shape": (-1,), "dtype": "float32", "format": "ND", "ori_shape": (15, 32), 
                     "ori_format": "ND", "range": [(1, 100)]}, 
                    {"shape": (-1,), "dtype": "float32", "format": "ND", "ori_shape": (15, 32), 
                     "ori_format": "ND", "range": [(1, 100)]}, 
                    {"shape": (-1,), "dtype": "float32", "format": "ND", "ori_shape": (15, 32), 
                     "ori_format": "ND", "range": [(1, 100)]}, 
                    ], 
         "case_name": "inv_grad_2", 
         "expect": "success", 
         "support_expect": True}


def test_import_lib(test_arg):
    import sys
    import importlib
    importlib.reload(sys.modules.get("impl.dynamic.binary_query_register"))



ut_case.add_case(["Ascend910A", "Ascend310P3"], case1)
ut_case.add_case(["Ascend910A", "Ascend310P3"], case2)
ut_case.add_case(["Ascend910A", "Ascend310P3"], case3)
ut_case.add_case(["Ascend910A", "Ascend310P3"], case4)
ut_case.add_cust_test_func(test_func=test_import_lib)

if __name__ == '__main__':
    ut_case.run(["Ascend310P3", "Ascend910A"])
