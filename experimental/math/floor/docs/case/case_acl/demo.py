import torch

types = [torch.int32, torch.uint8, torch.int8, torch.float32, torch.float16, torch.bfloat16]
for i in types:
# bool型输入的除法
    #a = torch.tensor([True, False, True], dtype=i)  # 转换为 [1.0, 0.0, 1.0]
    #b = torch.tensor([True, True, False], dtype=i)  # 转换为 [1.0, 1.0, 0.0]
    a = torch.tensor([3.3, False, True], dtype=i)  # 转换为 [1.0, 0.0, 1.0]
    b = torch.tensor([2.2, True, 100], dtype=i)  # 转换为 [1.0, 1.0, 0.0]

    result = torch.floor(a)
    print(result.dtype)
    print(result)  
# 输出：tensor([1.0000, 0.0000,    inf])
# 解释：1.0/1.0=1.0；0.0/1.0=0.0；1.0/0.0=inf
