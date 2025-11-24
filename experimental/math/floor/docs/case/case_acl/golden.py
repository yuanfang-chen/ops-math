import numpy as np
import os
import torch
import torch_npu
from ml_dtypes import bfloat16

def expect_func(x):
    if x.dtype == bfloat16:
        input_x = torch.tensor(x.astype(np.float32), dtype=torch.bfloat16)
    else:
        input_x = torch.from_numpy(x)

    dtype = input_x.dtype 
    golden = torch.floor(input_x).to(dtype)
    if x.dtype == bfloat16:
        return [golden.to(torch.float32).numpy().astype(bfloat16)]
    return [golden.numpy()]
