#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify it.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import torch
import numpy as np

def gen_golden(case_info: dict):
    input_desc = case_info["input_desc"]
    input0 = input_desc[0]
    val_min = input_desc[1]["value"]
    val_max = input_desc[2]["value"]
    input0_t = torch.from_numpy(input0["value"])

    if input0["dtype"] == "float16":
        input0_fp32 = input0_t.to(torch.float32)
        out_fp32 = torch.nn.functional.hardtanh(input0_fp32, val_min, val_max)
        out = out_fp32.numpy().astype(np.float16)
        return out

    result = torch.nn.functional.hardtanh(input0_t, val_min, val_max)
    return result.numpy()