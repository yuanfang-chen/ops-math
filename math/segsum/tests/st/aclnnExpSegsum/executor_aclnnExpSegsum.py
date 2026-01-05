#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

from abc import ABC

import torch

from atk.common.log import Logger
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.function_api import FunctionApi
from atk.configs.results_config import TaskResult
from atk.tasks.dataset.base_dataset import OpsDataset
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat
from atk.configs.results_config import OutputData

logging = Logger().get_logger()

try:
    import torch_npu
except Exception as e:
    logging.warning("import torch_npu failed!!!")

@register("segsum")
class FunctionSegsumApi(FunctionApi):

    def get_format(self, input_data: InputDataset, index=None, name=None):
        return AclFormat.ACL_FORMAT_ND

    def init_by_input_data(self, input_data: InputDataset):
        if self.device == "pyaclnn":
            del input_data.kwargs['format']
        elif self.device in ["cpu", "gpu", "npu"]:
            del input_data.kwargs['format']
    
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        def segsum(x):
            """More stable segment sum calculation."""
            T = x.size(-1)
            x = torch.unsqueeze(x, -1)
            shape_list = list(x.shape)
            shape_list[-1] = T
            x = x.expand(*shape_list)
            mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), diagonal=-1)
            x = x.masked_fill(~mask, 0)
            x_segsum = torch.cumsum(x, dim=-2)
            mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), diagonal=0)
            x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
            x_segsum = torch.exp(x_segsum)
            return x_segsum

        origin_dtype = input_data.kwargs["input"].dtype
        input = input_data.kwargs["input"]
        if self.device == 'cpu' and (input.dtype == torch.float16 or input.dtype == torch.bfloat16):
            output = segsum(input.to(torch.float32)).to(origin_dtype)
        else:
            output = segsum(input)
        return output

@register("segsum_exp")
class FunctionSegsumApi(FunctionApi):

    def get_format(self, input_data: InputDataset, index=None, name=None):
        return AclFormat.ACL_FORMAT_ND

    def init_by_input_data(self, input_data: InputDataset):
        if self.device == "pyaclnn":
            del input_data.kwargs['format']
        elif self.device in ["cpu", "gpu", "npu"]:
            del input_data.kwargs['format']
    
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        def segsum(x):
            """More stable segment sum calculation."""
            T = x.size(-1)
            x = torch.unsqueeze(x, -1)
            shape_list = list(x.shape)
            shape_list[-1] = T
            x = x.expand(*shape_list)
            mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), diagonal=-1)
            x = x.masked_fill(~mask, 0)
            x_segsum = torch.cumsum(x, dim=-2)
            mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), diagonal=0)
            x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
            x_segsum = torch.exp(x_segsum)
            return x_segsum

        origin_dtype = input_data.kwargs["input"].dtype
        input = input_data.kwargs["input"]
        if self.device == 'cpu' and (input.dtype == torch.float16 or input.dtype == torch.bfloat16):
            output = segsum(input.to(torch.float32)).to(origin_dtype)
        else:
            output = segsum(input)
        return output

    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnSegsumGetWorkspaceSize(const aclTensor *self, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)"

@register("segsum_discontinous")
class FunctionSegsumApi(FunctionApi):

    def get_format(self, input_data: InputDataset, index=None, name=None):
        return AclFormat.ACL_FORMAT_ND

    def init_by_input_data(self, input_data: InputDataset):
        if self.device == "pyaclnn":
            del input_data.kwargs['format']
        elif self.device in ["cpu", "gpu", "npu"]:
            del input_data.kwargs['format']
        origin_shape = input_data.kwargs['input'].shape
        if len(input_data.kwargs['input'].shape) == 3:
            input_data.kwargs['input'].transpose_(0, 1)
            input_data.kwargs['input'] = input_data.kwargs['input'].reshape(origin_shape)
    
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        def segsum(x):
            """More stable segment sum calculation."""
            T = x.size(-1)
            x = torch.unsqueeze(x, -1)
            shape_list = list(x.shape)
            shape_list[-1] = T
            x = x.expand(*shape_list)
            mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), diagonal=-1)
            x = x.masked_fill(~mask, 0)
            x_segsum = torch.cumsum(x, dim=-2)
            mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), diagonal=0)
            x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
            x_segsum = torch.exp(x_segsum)
            return x_segsum

        origin_dtype = input_data.kwargs["input"].dtype
        input = input_data.kwargs["input"]
        if self.device == 'cpu' and (input.dtype == torch.float16 or input.dtype == torch.bfloat16):
            output = segsum(input.to(torch.float32)).to(origin_dtype)
        else:
            output = segsum(input)
        return output
