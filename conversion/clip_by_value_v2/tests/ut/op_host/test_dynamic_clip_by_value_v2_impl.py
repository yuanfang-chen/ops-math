"""
This program is free software, you can redistribute it and/or modify it.
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This file is a part of the CANN Open Software.
Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.

ApproximateEqual ut case
"""
from op_test_frame.ut import OpUT

ut_case = OpUT("ClipByValueV2", "impl.dynamic.clip_by_value_v2", "clip_by_value_v2")

case1 = {"params": [{"shape": (-1, -1), "dtype": "float16", "format": "NHWC", "ori_shape": (5, 1),
                     "ori_format": "NHWC","range":[(1, 100), (1, 50)]},
                    {"shape": (-1,), "dtype": "float16", "format": "NHWC", "ori_shape": (1,),
                     "ori_format": "NHWC","range":[(1, 5)]},
                    {"shape": (-1,), "dtype": "float16", "format": "NHWC", "ori_shape": (1,),
                     "ori_format": "NHWC","range":[(1, 5)]},
                    {"shape": (-1, -1), "dtype": "float16", "format": "NHWC", "ori_shape": (5, 1),
                     "ori_format": "NHWC","range":[(1, 100), (1, 50)]}],
         "case_name": "broadcast_to_d_1",
         "expect": "success",
         "format_expect": [],
         "support_expect": True}

case2 = {"params": [{"shape": (-1, -1), "dtype": "int64", "format": "NHWC", "ori_shape": (5, 1),
                     "ori_format": "NHWC","range":[(1, 100), (1, 50)]},
                    {"shape": (-1,), "dtype": "int64", "format": "NHWC", "ori_shape": (1,),
                     "ori_format": "NHWC","range":[(1, 5)]},
                    {"shape": (-1,), "dtype": "int64", "format": "NHWC", "ori_shape": (1,),
                     "ori_format": "NHWC","range":[(1, 5)]},
                    {"shape": (-1, -1), "dtype": "int64", "format": "NHWC", "ori_shape": (5, 1),
                     "ori_format": "NHWC","range":[(1, 100), (1, 50)]}],
         "case_name": "broadcast_to_d_int64",
         "expect": "success",
         "format_expect": [],
         "support_expect": True}

ut_case.add_case(["Ascend910A"], case1)
ut_case.add_case(["Ascend910A"], case2)

if __name__ == '__main__':
    ut_case.run("Ascend910A")
