import numpy as np
import torch
# import torch_npu  # 若使用昇腾NPU，需导入该模块；CPU/GPU环境可注释
from ml_dtypes import bfloat16

def tanh_grad(dy, y):
    # 处理y的数据类型，转换为PyTorch张量
    if y.dtype == bfloat16:
        # bfloat16先转为float32构造张量（PyTorch对bfloat16运算更友好）
        tensor_y = torch.tensor(y.astype(np.float32), dtype=torch.bfloat16)
    else:
        # 其他类型直接从NumPy数组构造张量
        tensor_y = torch.from_numpy(y)

    # 处理dy的数据类型，需与y的张量类型一致
    if dy.dtype == bfloat16:
        tensor_dy = torch.tensor(dy.astype(np.float32), dtype=torch.bfloat16)
    else:
        # 确保dy的张量类型与y一致（避免类型不匹配错误）
        tensor_dy = torch.from_numpy(dy).to(tensor_y.dtype)

    # 计算tanh的梯度：dx = dy * (1 - y²)
    tensor_dx = tensor_dy * (1 - tensor_y ** 2)

    # 将结果转换回原始数据类型（与输入y一致）
    if y.dtype == bfloat16:
        # 先转为float32再转回bfloat16（避免直接转换的精度问题）
        dx = tensor_dx.to(torch.float32).numpy().astype(bfloat16)
    else:
        dx = tensor_dx.numpy()

    # 保持与expect_func一致的返回格式：列表形式
    return [dx]