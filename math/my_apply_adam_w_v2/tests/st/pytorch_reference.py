"""
PyTorch 参考实现：对标 torch.optim.AdamW 的 single_tensor_adamw 方法

参考：torch/optim/adamw.py
"""
import torch
import math
import numpy as np
from typing import Dict, Optional, Union


def apply_adam_w_pytorch(
    var: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    grad: np.ndarray,
    step: Union[int, np.ndarray],
    lr: float,
    beta1: float,
    beta2: float,
    epsilon: float,
    weight_decay: float,
    amsgrad: bool = False,
    maximize: bool = False,
    max_grad_norm: Optional[np.ndarray] = None
) -> Dict[str, np.ndarray]:
    """
    PyTorch 参考实现：对标 torch.optim.AdamW 的 single_tensor_adamw 方法
    
    参数映射：
        var -> param (待更新的权重参数)
        m -> exp_avg (一阶动量)
        v -> exp_avg_sq (二阶动量)
        max_grad_norm -> max_exp_avg_sq (AMSGrad 使用)
        grad -> grad (梯度)
        step -> step_t (迭代步数)
        lr -> lr (学习率)
        beta1 -> beta1 (一阶动量衰减率)
        beta2 -> beta2 (二阶动量衰减率)
        weight_decay -> weight_decay (权重衰减系数)
        epsilon -> eps (数值稳定性常数)
        amsgrad -> amsgrad (是否使用 AMSGrad)
        maximize -> maximize (是否最大化)
    
    返回:
        result: 包含更新后的 var, m, v, max_grad_norm 的字典
    """
    # 转换为 PyTorch Tensor
    param = torch.tensor(var, dtype=torch.float32, requires_grad=False)
    exp_avg = torch.tensor(m, dtype=torch.float32, requires_grad=False)
    exp_avg_sq = torch.tensor(v, dtype=torch.float32, requires_grad=False)
    grad_t = torch.tensor(grad, dtype=torch.float32, requires_grad=False)
    
    # 初始化 max_exp_avg_sq
    max_exp_avg_sq = None
    if amsgrad and max_grad_norm is not None:
        max_exp_avg_sq = torch.tensor(max_grad_norm, dtype=torch.float32, requires_grad=False)
    
    # 处理 step 参数
    step_t = int(step.item()) if isinstance(step, (torch.Tensor, np.ndarray)) else int(step)
    
    # 1. maximize 模式：梯度取反
    if maximize:
        grad_t = -grad_t
    
    step_t += 1
    
    # 2. 解耦权重衰减（AdamW 特性）
    param.mul_(1 - lr * weight_decay)
    
    # 3. 动量更新
    # m = beta1 * m + (1 - beta1) * grad
    exp_avg.lerp_(grad_t, 1 - beta1)
    
    # v = beta2 * v + (1 - beta2) * grad²
    exp_avg_sq.mul_(beta2).addcmul_(grad_t, grad_t, value=1 - beta2)
    
    # 4. 偏差校正
    bias_correction1 = 1 - beta1 ** step_t
    bias_correction2 = 1 - beta2 ** step_t
    step_size = lr / bias_correction1
    bias_correction2_sqrt = math.sqrt(bias_correction2)
    
    # 5. AMSGrad（可选）
    if amsgrad:
        if max_exp_avg_sq is not None:
            torch.maximum(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
            denom = (max_exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(epsilon)
        else:
            # 如果 amsgrad=True 但 max_grad_norm=None，则创建一个
            max_exp_avg_sq = exp_avg_sq.clone()
            denom = (max_exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(epsilon)
    else:
        denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(epsilon)
    
    # 6. 参数更新
    param.addcdiv_(exp_avg, denom, value=-step_size)
    
    # 构建返回结果
    result = {
        'var': param.numpy(),
        'm': exp_avg.numpy(),
        'v': exp_avg_sq.numpy(),
    }
    
    if amsgrad and max_exp_avg_sq is not None:
        result['max_grad_norm'] = max_exp_avg_sq.numpy()
    
    return result


def verify_precision(
    npu_result: Dict[str, np.ndarray],
    pytorch_result: Dict[str, np.ndarray],
    dtype: str = 'float32'
) -> tuple:
    """
    精度验证函数
    
    参数:
        npu_result: NPU 计算结果（dict）
        pytorch_result: PyTorch 参考结果（dict）
        dtype: 数据类型
    
    返回:
        (is_passed, max_error, mean_error)
    """
    # 精度标准（根据测试设计文档 4.1）
    rtol_map = {
        'float32': 1e-5,
        'float16': 1e-3,
        'bfloat16': 1e-2
    }
    atol_map = {
        'float32': 1e-8,
        'float16': 1e-5,
        'bfloat16': 1e-4
    }
    
    rtol = rtol_map.get(dtype, 1e-5)
    atol = atol_map.get(dtype, 1e-8)
    
    # 对比每个输出张量
    keys = ['var', 'm', 'v']
    if 'max_grad_norm' in npu_result:
        keys.append('max_grad_norm')
    
    max_error = 0.0
    mean_error = 0.0
    failed_keys = []
    
    for key in keys:
        if key not in npu_result or key not in pytorch_result:
            continue
            
        npu_arr = npu_result[key]
        ref_arr = pytorch_result[key]
        
        # 检查形状
        if npu_arr.shape != ref_arr.shape:
            print(f"❌ Shape mismatch for {key}: NPU {npu_arr.shape} vs Ref {ref_arr.shape}")
            return False, float('inf'), float('inf')
        
        # 计算误差
        diff = np.abs(npu_arr - ref_arr)
        max_err = np.max(diff)
        mean_err = np.mean(diff)
        
        max_error = max(max_error, max_err)
        mean_error += mean_err
        
        # 精度验证
        if not np.allclose(npu_arr, ref_arr, rtol=rtol, atol=atol):
            print(f"❌ Precision check failed for {key}:")
            print(f"   Max error: {max_err:.2e}, Mean error: {mean_err:.2e}")
            print(f"   Standard: rtol={rtol:.2e}, atol={atol:.2e}")
            print(f"   NPU result (first 10): {npu_arr.flatten()[:10]}")
            print(f"   Ref result (first 10): {ref_arr.flatten()[:10]}")
            failed_keys.append(key)
    
    if failed_keys:
        print(f"❌ Failed keys: {failed_keys}")
        return False, max_error, mean_error / len(keys)
    
    mean_error /= len(keys)
    print(f"✓ Precision check passed! Max error: {max_error:.2e}, Mean error: {mean_error:.2e}")
    
    return True, max_error, mean_error
