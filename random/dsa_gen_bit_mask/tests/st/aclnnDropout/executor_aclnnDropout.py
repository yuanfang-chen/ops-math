#!/usr/bin/env python3
# -- coding: utf-8 --
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import torch
import torch_npu
import numpy as np

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.dataset.base_dataset import OpsDataset

@register("ascend_aclnn_dropout")
class MethodAclnnDropoutApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(MethodAclnnDropoutApi, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.change_flag = None

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        self.input = input_data.kwargs['input']
        self.p = input_data.kwargs['p']
        self.train = input_data.kwargs['train']
        self.seed = input_data.kwargs["seed"]
        self.offset = input_data.kwargs["offset"]

        inputx = self.input.to(torch.float32).to("npu")
        torch_npu.npu.set_compile_mode(jit_compile = True)
        torch.npu.config.allow_internal_format = True
        mask = torch_npu._npu_dropout_gen_mask(inputx,
                                                 inputx.shape,
                                                 self.p,
                                                 self.seed,
                                                 self.offset,
                                                 parallel = False)
        output_data = torch_npu.npu_dropout_backward(self.input, mask, self.p)
        mask.zero_()
        
        return output_data, mask

@register("aclnn_dropout")
class DropoutAclnnApi(AclnnBaseApi):
    def after_call(self, output_packages):
        output1, output2 = super().after_call(output_packages)
        output2.zero_()
        
        return output1, output2