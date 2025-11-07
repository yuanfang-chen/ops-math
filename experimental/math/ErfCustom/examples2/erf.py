# Copyright 2021 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""
dynamic erf
"""

from impl.util.platform_adapter import tvm
from impl.util.platform_adapter import tbe
from impl.util.platform_adapter import para_check
from impl.util.platform_adapter import shape_util
from impl.util.platform_adapter import tbe_platform
from impl.util.platform_adapter import classify
from impl.util.platform_adapter import OpPatternMode
from impl.util.platform_adapter import register_operator
from impl.util.platform_adapter import register_operator_compute
from impl.util import util_soc_common


def erf_compute_with_simplified_formula(input_x):
    """
    Use the simplified formula to calulate the erf.
    """
    dtype = input_x.dtype
    ori_dtype = input_x.dtype
    if dtype == "float16" and tbe_platform.api_check_support("tbe.dsl.vdiv", "float32"):
        dtype = "float32"
        input_x = tbe.cast_to(input_x, "float32")

    const_pos_threshold = tvm.const(3.92, dtype=dtype)
    const_neg_threshold = tvm.const(-3.92, dtype=dtype)
    input_x = tbe.vmins(input_x, const_pos_threshold)
    input_x = tbe.vmaxs(input_x, const_neg_threshold)

    x2 = tbe.vmul(input_x, input_x)

    numer = tbe.vmuls(x2, tvm.const(0.53443748819e-1, dtype=dtype))
    numer = tbe.vadds(numer, tvm.const(0.75517016694e1, dtype=dtype))
    numer = tbe.vmul(numer, x2)
    numer = tbe.vadds(numer, tvm.const(0.10162808918e3, dtype=dtype))
    numer = tbe.vmul(numer, x2)
    numer = tbe.vadds(numer, tvm.const(0.13938061484e4, dtype=dtype))
    numer = tbe.vmul(numer, x2)
    numer = tbe.vadds(numer, tvm.const(0.50637915060e4, dtype=dtype))
    numer = tbe.vmul(numer, x2)
    numer = tbe.vadds(numer, tvm.const(0.29639384698e5, dtype=dtype))
    numer = tbe.vmul(numer, input_x)

    denom = tbe.vadds(x2, tvm.const(0.31212858877e2, dtype=dtype))
    denom = tbe.vmul(denom, x2)
    denom = tbe.vadds(denom, tvm.const(0.39856963806e3, dtype=dtype))
    denom = tbe.vmul(denom, x2)
    denom = tbe.vadds(denom, tvm.const(0.30231248150e4, dtype=dtype))
    denom = tbe.vmul(denom, x2)
    denom = tbe.vadds(denom, tvm.const(0.13243365831e5, dtype=dtype))
    denom = tbe.vmul(denom, x2)
    denom = tbe.vadds(denom, tvm.const(0.26267224157e5, dtype=dtype))

    res = tbe.vdiv(numer, denom)

    if dtype != ori_dtype:
        res = tbe.cast_to(res, ori_dtype)

    return res


# 'pylint: disable=locally-disabled,unused-argument,too-many-locals,too-many-statements,invalid-name
@register_operator_compute("Erf", op_mode="dynamic", support_fusion=True, support_bfp16=True)
def erf_compute(input_x, output_y, kernel_name="erf"):
    """
    compute erf

    Parameters
    ----------
    input_x: TVM tensor
        the placeholder of input data
    output_y: dict
        he dict of output_data, include keys(shape and dtype)
    kernel_name: str
        kernel name, default value is "erf"

    Returns
    -------
    erf_result: TVM tensor
        the =result of compute
    """
    if util_soc_common.after_v200():
        return erf_compute_with_simplified_formula(input_x)

@register_operator("Erf")
@para_check.check_op_params(para_check.REQUIRED_INPUT, para_check.REQUIRED_OUTPUT,
                            para_check.KERNEL_NAME)
def erf(input_x, output_y, kernel_name="erf"):
    """
    algorithm: erf
    Computes the Gauss error function of `x` element-wise

    Parameters
    ----------
    input_x: dict
        shape and dtype of input, only support bfloat16, float16, float32
    output_y: dict
        shape and dtype of output, should be same shape and type as input
    kernel_name: str
        kernel name, default value is "erf"

    Returns
    -------
    None
    """
    dtype_input = input_x.get("dtype")
    dtype_input = dtype_input.lower()
    check_list = ("float16", "float32", "bfloat16")
    para_check.check_dtype(dtype_input, check_list, param_name="input_x")

    schedules, tensors = [], []
    ins = classify([input_x], OpPatternMode.ELEWISE)
    for (_x,) in ins:
        with tbe.compute():
            x_shape = shape_util.variable_shape([_x])
            data_input = tvm.placeholder(x_shape[0], dtype=dtype_input,
                                         name="data_input")
            res = erf_compute(data_input, output_y, kernel_name)
            tensors.append([data_input, res])
        with tvm.target.cce():
            sch = tbe.auto_schedule(res)
        schedules.append(sch)

    config = {"name": kernel_name,
              "tensor_list": tensors,
              "bool_storage_as_1bit": False}
    tbe.build(schedules, config)


# 算子调用
if __name__ == '__main__':
    # 测试用例1-10
    input_output_dict_1 = {"shape": [1022], "format": "ND", "ori_shape": [1022], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_1, input_output_dict_1, kernel_name="erf_case_1")
    
    input_output_dict_2 = {"shape": [2, 1024], "format": "ND", "ori_shape": [2, 1024], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_2, input_output_dict_2, kernel_name="erf_case_2")
    
    input_output_dict_3 = {"shape": [4, 8, 512], "format": "ND", "ori_shape": [4, 8, 512], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_3, input_output_dict_3, kernel_name="erf_case_3")
    
    input_output_dict_4 = {"shape": [16, 32, 64], "format": "ND", "ori_shape": [16, 32, 64], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_4, input_output_dict_4, kernel_name="erf_case_4")
    
    input_output_dict_5 = {"shape": [2, 4, 8, 16], "format": "ND", "ori_shape": [2, 4, 8, 16], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_5, input_output_dict_5, kernel_name="erf_case_5")
    
    input_output_dict_6 = {"shape": [1024], "format": "ND", "ori_shape": [1024], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_6, input_output_dict_6, kernel_name="erf_case_6")
    
    input_output_dict_7 = {"shape": [2, 1024], "format": "ND", "ori_shape": [2, 1024], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_7, input_output_dict_7, kernel_name="erf_case_7")
    
    input_output_dict_8 = {"shape": [4, 8, 512], "format": "ND", "ori_shape": [4, 8, 512], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_8, input_output_dict_8, kernel_name="erf_case_8")
    
    input_output_dict_9 = {"shape": [16, 32, 64], "format": "ND", "ori_shape": [16, 32, 64], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_9, input_output_dict_9, kernel_name="erf_case_9")
    
    input_output_dict_10 = {"shape": [2, 4, 8, 16], "format": "ND", "ori_shape": [2, 4, 8, 16], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_10, input_output_dict_10, kernel_name="erf_case_10")
    
    # 测试用例11-20
    input_output_dict_11 = {"shape": [2048], "format": "ND", "ori_shape": [2048], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_11, input_output_dict_11, kernel_name="erf_case_11")
    
    input_output_dict_12 = {"shape": [2, 2048], "format": "ND", "ori_shape": [2, 2048], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_12, input_output_dict_12, kernel_name="erf_case_12")
    
    input_output_dict_13 = {"shape": [4, 8, 1024], "format": "ND", "ori_shape": [4, 8, 1024], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_13, input_output_dict_13, kernel_name="erf_case_13")
    
    input_output_dict_14 = {"shape": [16, 32, 64], "format": "ND", "ori_shape": [16, 32, 64], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_14, input_output_dict_14, kernel_name="erf_case_14")
    
    input_output_dict_15 = {"shape": [2, 4, 8, 16], "format": "ND", "ori_shape": [2, 4, 8, 16], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_15, input_output_dict_15, kernel_name="erf_case_15")
    
    input_output_dict_16 = {"shape": [1024], "format": "ND", "ori_shape": [1024], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_16, input_output_dict_16, kernel_name="erf_case_16")
    
    input_output_dict_17 = {"shape": [2, 1024], "format": "ND", "ori_shape": [2, 1024], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_17, input_output_dict_17, kernel_name="erf_case_17")
    
    input_output_dict_18 = {"shape": [4, 8, 512], "format": "ND", "ori_shape": [4, 8, 512], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_18, input_output_dict_18, kernel_name="erf_case_18")
    
    input_output_dict_19 = {"shape": [16, 32, 64], "format": "ND", "ori_shape": [16, 32, 64], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_19, input_output_dict_19, kernel_name="erf_case_19")
    
    input_output_dict_20 = {"shape": [2, 4, 8, 16], "format": "ND", "ori_shape": [2, 4, 8, 16], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_20, input_output_dict_20, kernel_name="erf_case_20")
    
    # 测试用例21-30
    input_output_dict_21 = {"shape": [1024], "format": "ND", "ori_shape": [1024], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_21, input_output_dict_21, kernel_name="erf_case_21")
    
    input_output_dict_22 = {"shape": [2, 1024], "format": "ND", "ori_shape": [2, 1024], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_22, input_output_dict_22, kernel_name="erf_case_22")
    
    input_output_dict_23 = {"shape": [4, 8, 512], "format": "ND", "ori_shape": [4, 8, 512], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_23, input_output_dict_23, kernel_name="erf_case_23")
    
    input_output_dict_24 = {"shape": [16, 32, 64], "format": "ND", "ori_shape": [16, 32, 64], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_24, input_output_dict_24, kernel_name="erf_case_24")
    
    input_output_dict_25 = {"shape": [2, 4, 8, 16], "format": "ND", "ori_shape": [2, 4, 8, 16], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_25, input_output_dict_25, kernel_name="erf_case_25")
    
    input_output_dict_26 = {"shape": [2, 4, 8, 16, 32], "format": "ND", "ori_shape": [2, 4, 8, 16, 32], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_26, input_output_dict_26, kernel_name="erf_case_26")
    
    input_output_dict_27 = {"shape": [2, 4, 8, 16, 32, 64], "format": "ND", "ori_shape": [2, 4, 8, 16, 32, 64], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_27, input_output_dict_27, kernel_name="erf_case_27")
    
    input_output_dict_28 = {"shape": [2, 4, 8, 16, 32, 64, 128], "format": "ND", "ori_shape": [2, 4, 8, 16, 32, 64, 128], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_28, input_output_dict_28, kernel_name="erf_case_28")
    
    input_output_dict_29 = {"shape": [2, 3, 4, 5, 6, 7, 32, 32], "format": "ND", "ori_shape": [2, 3, 4, 5, 6, 7, 32, 32], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_29, input_output_dict_29, kernel_name="erf_case_29")
    
    input_output_dict_30 = {"shape": [2, 3, 4, 5, 6, 7, 8, 8], "format": "ND", "ori_shape": [2, 3, 4, 5, 6, 7, 8, 8], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_30, input_output_dict_30, kernel_name="erf_case_30")
    
    # 测试用例31-40
    input_output_dict_31 = {"shape": [2, 4, 8, 16, 32], "format": "ND", "ori_shape": [2, 4, 8, 16, 32], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_31, input_output_dict_31, kernel_name="erf_case_31")
    
    input_output_dict_32 = {"shape": [2, 4, 8, 16, 32, 64], "format": "ND", "ori_shape": [2, 4, 8, 16, 32, 64], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_32, input_output_dict_32, kernel_name="erf_case_32")
    
    input_output_dict_33 = {"shape": [2, 4, 8, 16, 32, 64, 128], "format": "ND", "ori_shape": [2, 4, 8, 16, 32, 64, 128], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_33, input_output_dict_33, kernel_name="erf_case_33")
    
    input_output_dict_34 = {"shape": [2, 4, 8, 8, 8, 8, 16, 15], "format": "ND", "ori_shape": [2, 4, 8, 8, 8, 8, 16, 15], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_34, input_output_dict_34, kernel_name="erf_case_34")
    
    input_output_dict_35 = {"shape": [2, 4, 8, 7, 8, 7, 7, 6], "format": "ND", "ori_shape": [2, 4, 8, 7, 8, 7, 7, 6], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_35, input_output_dict_35, kernel_name="erf_case_35")
    
    input_output_dict_36 = {"shape": [2], "format": "ND", "ori_shape": [2], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_36, input_output_dict_36, kernel_name="erf_case_36")
    
    input_output_dict_37 = {"shape": [2, 4], "format": "ND", "ori_shape": [2, 4], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_37, input_output_dict_37, kernel_name="erf_case_37")
    
    input_output_dict_38 = {"shape": [2, 4, 6], "format": "ND", "ori_shape": [2, 4, 6], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_38, input_output_dict_38, kernel_name="erf_case_38")
    
    input_output_dict_39 = {"shape": [2, 4, 6, 8], "format": "ND", "ori_shape": [2, 4, 6, 8], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_39, input_output_dict_39, kernel_name="erf_case_39")
    
    input_output_dict_40 = {"shape": [2, 4, 6, 8, 10], "format": "ND", "ori_shape": [2, 4, 6, 8, 10], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_40, input_output_dict_40, kernel_name="erf_case_40")
    
    # 测试用例41-50
    input_output_dict_41 = {"shape": [2], "format": "ND", "ori_shape": [2], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_41, input_output_dict_41, kernel_name="erf_case_41")
    
    input_output_dict_42 = {"shape": [2, 4], "format": "ND", "ori_shape": [2, 4], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_42, input_output_dict_42, kernel_name="erf_case_42")
    
    input_output_dict_43 = {"shape": [2, 4, 6], "format": "ND", "ori_shape": [2, 4, 6], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_43, input_output_dict_43, kernel_name="erf_case_43")
    
    input_output_dict_44 = {"shape": [2, 4, 6, 8], "format": "ND", "ori_shape": [2, 4, 6, 8], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_44, input_output_dict_44, kernel_name="erf_case_44")
    
    input_output_dict_45 = {"shape": [2, 4, 6, 8, 10], "format": "ND", "ori_shape": [2, 4, 6, 8, 10], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_45, input_output_dict_45, kernel_name="erf_case_45")
    
    input_output_dict_46 = {"shape": [1000000], "format": "ND", "ori_shape": [1000000], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_46, input_output_dict_46, kernel_name="erf_case_46")
    
    input_output_dict_47 = {"shape": [1000, 1000], "format": "ND", "ori_shape": [1000, 1000], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_47, input_output_dict_47, kernel_name="erf_case_47")
    
    input_output_dict_48 = {"shape": [100, 100, 100], "format": "ND", "ori_shape": [100, 100, 100], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_48, input_output_dict_48, kernel_name="erf_case_48")
    
    input_output_dict_49 = {"shape": [50, 50, 50, 50], "format": "ND", "ori_shape": [50, 50, 50, 50], "ori_format": "ND", "dtype": "float16"}
    erf(input_output_dict_49, input_output_dict_49, kernel_name="erf_case_49")
    
    input_output_dict_50 = {"shape": [20, 20, 20, 20, 20], "format": "ND", "ori_shape": [20, 20, 20, 20, 20], "ori_format": "ND", "dtype": "float32"}
    erf(input_output_dict_50, input_output_dict_50, kernel_name="erf_case_50")