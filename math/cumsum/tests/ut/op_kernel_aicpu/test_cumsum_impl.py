"""
/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
Cumsum ut case
"""
from op_test_frame.ut import OpUT
from op_test_frame.common import precision_info
import numpy as np

ut_case = OpUT("Cumsum", "impl.dynamic.cumsum", "cumsum")

case1 = {
    "params": [
        {
            "shape": (-1, 28, 52),
            "dtype": "float32",
            "format": "ND",
            "ori_shape": (16, 28, 52),
            "ori_format": "ND"
        },  #x
        {
            "shape": (1,),
            "dtype": "int32",
            "format": "ND",
            "ori_shape": (1,),
            "ori_format": "ND",
            "value": [1]
        },  #axis
        {
            "shape": (-1, 28, 52),
            "dtype": "float32",
            "format": "ND",
            "ori_shape": (16, 28, 52),
            "ori_format": "ND"
        }  #y
    ],
    "case_name": "Cumsum_1",
    "expect": "success",
    "support_expect": True
}

case2 = {
    "params": [
        {
            "shape": (-1, 28, 52),
            "dtype": "float32",
            "format": "ND",
            "ori_shape": (16, 28, 52),
            "ori_format": "ND"
        },  #x
        {
            "shape": (1,),
            "dtype": "int32",
            "format": "ND",
            "ori_shape": (1,),
            "ori_format": "ND",
            "value": [2]
        },  #axis
        {
            "shape": (-1, 28, 52),
            "dtype": "float32",
            "format": "ND",
            "ori_shape": (16, 28, 52),
            "ori_format": "ND"
        }  #y
    ],
    "case_name": "Cumsum_2",
    "expect": "success",
    "support_expect": True
}

case3 = {
    "params": [
        {
            "shape": (-1, 28, 52),
            "dtype": "float32",
            "format": "ND",
            "ori_shape": (16, 28, 52),
            "ori_format": "ND"
        },  #x
        {
            "shape": (1,),
            "dtype": "int32",
            "format": "ND",
            "ori_shape": (1,),
            "ori_format": "ND",
            "value": [2]
        },  #axis
        {
            "shape": (-1, 28, 52),
            "dtype": "float32",
            "format": "ND",
            "ori_shape": (16, 28, 52),
            "ori_format": "ND"
        },
        True,
        True
    ],
    "case_name": "Cumsum_2",
    "expect": "success",
    "support_expect": True
}

case4 = {
    "params": [
        {
            "shape": (-2,),
            "dtype": "float32",
            "format": "ND",
            "ori_shape": (-2,),
            "ori_format": "ND"
        },  #x
        {
            "shape": (-2,),
            "dtype": "int32",
            "format": "ND",
            "ori_shape": (-2,),
            "ori_format": "ND"
        },  #axis
        {
            "shape": (-2,),
            "dtype": "float32",
            "format": "ND",
            "ori_shape": (-2,),
            "ori_format": "ND"
        },
        True,
        True
    ],
    "case_name": "Cumsum_4",
    "expect": "success",
    "support_expect": True
}

case5 = {
    "params": [
        {
            "shape": (-2,),
            "dtype": "float32",
            "format": "ND",
            "ori_shape": (-2,),
            "ori_format": "ND"
        },  #x
        {
            "shape": (-2,),
            "dtype": "int32",
            "format": "ND",
            "ori_shape": (-2,),
            "ori_format": "ND"
        },  #axis
        {
            "shape": (-2,),
            "dtype": "float32",
            "format": "ND",
            "ori_shape": (-2,),
            "ori_format": "ND"
        },
        True,
        False
    ],
    "case_name": "Cumsum_4",
    "expect": "success",
    "support_expect": True
}

case6 = {
    "params": [
        {
            "shape": (-2,),
            "dtype": "float32",
            "format": "ND",
            "ori_shape": (-2,),
            "ori_format": "ND"
        },  #x
        {
            "shape": (-2,),
            "dtype": "int32",
            "format": "ND",
            "ori_shape": (-2,),
            "ori_format": "ND"
        },  #axis
        {
            "shape": (-2,),
            "dtype": "float32",
            "format": "ND",
            "ori_shape": (-2,),
            "ori_format": "ND"
        },
        False,
        True
    ],
    "case_name": "Cumsum_4",
    "expect": "success",
    "support_expect": True
}


case7 = {
    "params": [
        {
            "shape": (-1, 28, 52),
            "dtype": "float16",
            "format": "ND",
            "ori_shape": (16, 28, 52),
            "ori_format": "ND"
        },  #x
        {
            "shape": (1,),
            "dtype": "int32",
            "format": "ND",
            "ori_shape": (1,),
            "ori_format": "ND",
            "const_value": [2]
        },  #axis
        {
            "shape": (-1, 28, 52),
            "dtype": "float16",
            "format": "ND",
            "ori_shape": (16, 28, 52),
            "ori_format": "ND"
        }  #y
    ],
    "case_name": "Cumsum_7",
    "expect": "success",
    "support_expect": True
}
ut_case.add_case(["Ascend910A"], case1)
ut_case.add_case(["Ascend910A"], case2)
ut_case.add_case(["Ascend910A"], case3)
ut_case.add_case(["all"], case4)
ut_case.add_case(["all"], case5)
ut_case.add_case(["all"], case6)
ut_case.add_case(["all"], case7)


def calc_expect_func(x, y, z):
    x_value = x.get("value")
    res = np.cumsum(x_value, axis=y.get("value")[0])
    return (res,)

precision_case1 = {
       "params": [{
        "shape": (-1, 28, 52),
        "dtype": "float32",
        "format": "ND",
        "ori_format": "ND",
        "range": [(16, 200),],
        "ori_shape": (16, 28, 52),
        "run_shape": (16, 28, 52),
        "param_type": "input",
        "value": np.ones((16, 28, 52), dtype=np.float32)
    }, {
        "shape": (1,),
        "dtype": "int32",
        "format": "ND",
        "ori_format": "ND",
        "range": [(1, 1)],
        "run_shape": (1,),
        "ori_shape": (1,),
        "param_type": "input",
        "value_need_in_tiling": True,
        "value": np.array([1]),
        "const_value": [1],
    }, {
        "shape": (-1, 28, 52),
        "dtype": "float32",
        "format": "ND",
        "ori_format": "ND",
        "range": [(16, 200),],
        "run_shape": (16,28, 52),
        "ori_shape": (16, 28, 52),
        "param_type": "output"
    }],
    "calc_expect_func": calc_expect_func,
    "precision_standard": precision_info.PrecisionStandard(0.0001, 0.0001),
}

precision_case2 = {
       "params": [{
        "shape": (-1, 28, 52),
        "dtype": "float32",
        "format": "ND",
        "ori_format": "ND",
        "range": [(16, 200),],
        "ori_shape": (16, 28, 52),
        "run_shape": (16, 28, 52),
        "param_type": "input",
        "value": np.ones((16, 28, 52), dtype=np.float32)
    }, {
        "shape": (1,),
        "dtype": "int32",
        "format": "ND",
        "ori_format": "ND",
        "range": [(1, 1)],
        "run_shape": (1,),
        "ori_shape": (1,),
        "param_type": "input",
        "value_need_in_tiling": True,
        "value": np.array([2]),
        "const_value": [2],
    }, {
        "shape": (-1, 28, 52),
        "dtype": "float32",
        "format": "ND",
        "ori_format": "ND",
        "range": [(16, 200),],
        "run_shape": (16,28, 52),
        "ori_shape": (16, 28, 52),
        "param_type": "output"
    }],
    "calc_expect_func": calc_expect_func,
    "precision_standard": precision_info.PrecisionStandard(0.0001, 0.0001),
}

precision_case3 = {
       "params": [{
        "shape": (-1, 1),
        "dtype": "float32",
        "format": "ND",
        "ori_format": "ND",
        "range": [(1, 1000),],
        "ori_shape": (-1, 1),
        "run_shape": (16,1),
        "param_type": "input",
        "value": np.ones((16, 1), dtype=np.float32)
    }, {
        "shape": (1,),
        "dtype": "int32",
        "format": "ND",
        "ori_format": "ND",
        "range": [(1, 10)],
        "run_shape": (1,),
        "ori_shape": (1,),
        "param_type": "input",
        "value_need_in_tiling": True,
        "value": np.array([1]),
        "const_value": [1],
    }, {
    "shape": (-1, 1),
        "dtype": "float32",
        "format": "ND",
        "ori_format": "ND",
        "range": [(1, 1000)],
        "ori_shape": (-1, 1),
        "run_shape": (16, 1),
        "param_type": "output"
    }],
    "calc_expect_func": calc_expect_func,
    "precision_standard": precision_info.PrecisionStandard(0.0001, 0.0001),
}

precision_case4 = {
       "params": [{
        "shape": (-1, 28, 52),
        "dtype": "int8",
        "format": "ND",
        "ori_format": "ND",
        "range": [(16, 200),],
        "ori_shape": (16, 28, 52),
        "run_shape": (16, 28, 52),
        "param_type": "input",
        "value": np.ones((16, 28, 52), dtype=np.int8)
    }, {
        "shape": (1,),
        "dtype": "int32",
        "format": "ND",
        "ori_format": "ND",
        "range": [(1, 1)],
        "run_shape": (1,),
        "ori_shape": (1,),
        "param_type": "input",
        "value_need_in_tiling": True,
        "value": np.array([2]),
        "const_value": [2],
    }, {
        "shape": (-1, 28, 52),
        "dtype": "int8",
        "format": "ND",
        "ori_format": "ND",
        "range": [(16, 200),],
        "run_shape": (16,28, 52),
        "ori_shape": (16, 28, 52),
        "param_type": "output"
    }],
    "calc_expect_func": calc_expect_func,
    "precision_standard": precision_info.PrecisionStandard(0.0001, 0.0001),
}
# ut_case.add_precision_case("all", precision_case1)
# ut_case.add_precision_case("all", precision_case2)
# ut_case.add_precision_case("all", precision_case3)
# ut_case.add_precision_case("all", precision_case4)

def test_op_cumsum_ascend910B_test_bf16(test_arg):
    from impl.dynamic.cumsum import cumsum
    from impl.util.platform_adapter import tbe_context
    from impl.util.platform_adapter import set_current_compile_soc_info

    set_current_compile_soc_info("Ascend910B2")
    with tbe_context.op_context.OpContext("dynamic"):
        cumsum({"dtype": "bfloat16", "format": "ND", "ori_format": "ND", "ori_shape": (16, 64000), "shape": (16, 64000), "param_type": "input"},
               {"dtype": "int32", "format": "ND", "ori_format": "ND", "ori_shape": (1,), "shape": (1,), "param_type": "input"},
               {"dtype": "bfloat16", "format": "ND", "ori_format": "ND", "ori_shape": (16, 64000), "shape": (16, 64000), "param_type": "output"},
               False,
               False)
ut_case.add_cust_test_func("Ascend910A", test_func=test_op_cumsum_ascend910B_test_bf16)

def test_op_cumsum_ascend910B_test_f16(test_arg):
    from impl.dynamic.cumsum import cumsum
    from impl.util.platform_adapter import tbe_context
    from impl.util.platform_adapter import set_current_compile_soc_info

    set_current_compile_soc_info("Ascend910B2")
    with tbe_context.op_context.OpContext("dynamic"):
        cumsum({"dtype": "float16", "format": "ND", "ori_format": "ND", "ori_shape": (16, 60064), "shape": (16, 60064), "param_type": "input"},
               {"dtype": "int32", "format": "ND", "ori_format": "ND", "ori_shape": (1,), "shape": (1,), "param_type": "input"},
               {"dtype": "float16", "format": "ND", "ori_format": "ND", "ori_shape": (16, 60064), "shape": (16, 60064), "param_type": "output"},
               False,
               False)
ut_case.add_cust_test_func("Ascend910A", test_func=test_op_cumsum_ascend910B_test_f16)

def test_op_cumsum_ascend910B_test_f32(test_arg):
    from impl.dynamic.cumsum import cumsum
    from impl.util.platform_adapter import tbe_context
    from impl.util.platform_adapter import set_current_compile_soc_info

    set_current_compile_soc_info("Ascend910B2")
    with tbe_context.op_context.OpContext("dynamic"):
        cumsum({"dtype": "float32", "format": "ND", "ori_format": "ND", "ori_shape": (16, 60064), "shape": (16, 60064), "param_type": "input"},
               {"dtype": "int32", "format": "ND", "ori_format": "ND", "ori_shape": (1,), "shape": (1,), "param_type": "input"},
               {"dtype": "float32", "format": "ND", "ori_format": "ND", "ori_shape": (16, 60064), "shape": (16, 60064), "param_type": "output"},
               False,
               False)
ut_case.add_cust_test_func("Ascend910A", test_func=test_op_cumsum_ascend910B_test_f32)

def test_op_cumsum_ascend035_test_f16(test_arg):
    from impl.dynamic.cumsum import cumsum
    from impl.util.platform_adapter import tbe_context
    from impl.util.platform_adapter import set_current_compile_soc_info

    set_current_compile_soc_info("Ascend035")
    with tbe_context.op_context.OpContext("dynamic"):
        cumsum({"dtype": "float16", "format": "ND", "ori_format": "ND", "ori_shape": (16, 60064), "shape": (16, 60064), "param_type": "input"},
               {"dtype": "int32", "format": "ND", "ori_format": "ND", "ori_shape": (1,), "shape": (1,), "param_type": "input"},
               {"dtype": "float16", "format": "ND", "ori_format": "ND", "ori_shape": (16, 60064), "shape": (16, 60064), "param_type": "output"},
               False,
               False)
ut_case.add_cust_test_func("Ascend910A", test_func=test_op_cumsum_ascend035_test_f16)

def test_op_cumsum_ascend035a_net_f16(test_arg):
    from impl.dynamic.cumsum import cumsum
    from impl.util.platform_adapter import tbe_context
    from impl.util.platform_adapter import set_current_compile_soc_info

    set_current_compile_soc_info("Ascend035")
    with tbe_context.op_context.OpContext("dynamic"):
        cumsum({"dtype": "float16", "format": "ND", "ori_format": "ND", "ori_shape": (64, 1525), "shape": (64, 1525), "param_type": "input"},
               {"dtype": "int32", "format": "ND", "ori_format": "ND", "ori_shape": (1,), "shape": (1,), "param_type": "input"},
               {"dtype": "float16", "format": "ND", "ori_format": "ND", "ori_shape": (64, 1525), "shape": (64, 1525), "param_type": "output"},
               False,
               False)
ut_case.add_cust_test_func("Ascend910A", test_func=test_op_cumsum_ascend035a_net_f16)

def test_op_cumsum_ascend910_test_f16_204(test_arg):
    from impl.dynamic.cumsum import cumsum
    from impl.util.platform_adapter import tbe_context
    from impl.util.platform_adapter import set_current_compile_soc_info

    set_current_compile_soc_info("Ascend910A")
    with tbe_context.op_context.OpContext("dynamic"):
        cumsum({"dtype": "float16", "format": "ND", "ori_format": "ND", "ori_shape": (16, 60064), "shape": (16, 60064), "param_type": "input"},
               {"dtype": "int32", "format": "ND", "ori_format": "ND", "ori_shape": (1,), "shape": (1,), "param_type": "input"},
               {"dtype": "float16", "format": "ND", "ori_format": "ND", "ori_shape": (16, 60064), "shape": (16, 60064), "param_type": "output"},
               False,
               False)
ut_case.add_cust_test_func("Ascend910A", test_func=test_op_cumsum_ascend910_test_f16_204)

def test_import_const(_):
    import sys
    import importlib
    importlib.reload(sys.modules.get("impl.dynamic.cum_computer"))
    import impl.dynamic.cum_computer as computer
    assert computer.Constant.TILING_ARG_NUM == 8

ut_case.add_cust_test_func(test_func=test_import_const)

if __name__ == "__main__":
    simulator_lib_path = "/usr/local/Ascend/latest/tools/simulator/"
    ut_case.run(["Ascend910A"], simulator_mode="pv", simulator_lib_path=simulator_lib_path)
