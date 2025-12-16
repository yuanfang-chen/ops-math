import numpy as np
from ml_dtypes import bfloat16

def tanh_grad(dy, y):
    original_dtype = y.dtype
    
    # 将输入转换为float32进行计算，保证精度
    if original_dtype == bfloat16:
        y_float32 = y.astype(np.float32)
        dy_float32 = dy.astype(np.float32)
    elif original_dtype == np.float16:
        y_float32 = y.astype(np.float32)
        dy_float32 = dy.astype(np.float32)
    else:
        y_float32 = y
        dy_float32 = dy
    
    dx_float32 = dy_float32 * (1.0 - y_float32 * y_float32)
    
    # 转换回原始数据类型
    if original_dtype == bfloat16:
        dx = dx_float32.astype(bfloat16)
    elif original_dtype == np.float16:
        dx = dx_float32.astype(np.float16)
    else:
        dx = dx_float32
    
    return [dx]