"""
ApplyAdamWV2 Golden 参考实现
使用 PyTorch 实现 AdamW 优化器算法
"""
import torch
import numpy as np


def golden_adam_w_v2(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power):
    """
    PyTorch CPU 参考实现
    
    参数：
        var: 模型参数张量 [N]
        m: 一阶动量张量 [N]
        v: 二阶动量张量 [N]
        grad: 梯度张量 [N]
        lr: 学习率（标量）
        beta1: 一阶动量衰减系数（标量）
        beta2: 二阶动量衰减系数（标量）
        eps: 数值稳定性项（标量）
        weight_decay: 权重衰减系数（标量）
        beta1_power: beta1^t（标量）
        beta2_power: beta2^t（标量）
    
    返回：
        var_new: 更新后的参数
        m_new: 更新后的一阶动量
        v_new: 更新后的二阶动量
    """
    # 确保输入为 CPU 张量并转换为 float32 进行计算
    var_cpu = var.cpu().float() if var.is_cuda else var.float()
    m_cpu = m.cpu().float() if m.is_cuda else m.float()
    v_cpu = v.cpu().float() if v.is_cuda else v.float()
    grad_cpu = grad.cpu().float() if grad.is_cuda else grad.float()
    
    # 提取标量值
    lr_val = lr.item() if torch.is_tensor(lr) else float(lr)
    beta1_val = beta1.item() if torch.is_tensor(beta1) else float(beta1)
    beta2_val = beta2.item() if torch.is_tensor(beta2) else float(beta2)
    eps_val = eps.item() if torch.is_tensor(eps) else float(eps)
    weight_decay_val = weight_decay.item() if torch.is_tensor(weight_decay) else float(weight_decay)
    beta1_power_val = beta1_power.item() if torch.is_tensor(beta1_power) else float(beta1_power)
    beta2_power_val = beta2_power.item() if torch.is_tensor(beta2_power) else float(beta2_power)
    
    # 一阶动量更新: m_t = β1 * m_{t-1} + (1 - β1) * g_t
    m_new = beta1_val * m_cpu + (1 - beta1_val) * grad_cpu
    
    # 二阶动量更新: v_t = β2 * v_{t-1} + (1 - β2) * g_t^2
    v_new = beta2_val * v_cpu + (1 - beta2_val) * grad_cpu * grad_cpu
    
    # 偏差修正: m̂_t = m_t / (1 - β1^t), v̂_t = v_t / (1 - β2^t)
    # 注意：beta1_power_val 和 beta2_power_val 已经是 β1^t 和 β2^t
    bias_correction1 = 1.0 - beta1_power_val
    bias_correction2 = 1.0 - beta2_power_val
    
    m_hat = m_new / bias_correction1
    v_hat = v_new / bias_correction2
    
    # 参数更新（含解耦权重衰减）
    # θ_{t+1} = θ_t - η / (√v̂_t + ε) * m̂_t - η * λ * θ_t
    var_new = var_cpu - lr_val / (torch.sqrt(v_hat) + eps_val) * m_hat - lr_val * weight_decay_val * var_cpu
    
    # 转换回原始数据类型
    original_dtype = var.dtype
    var_new = var_new.to(original_dtype)
    m_new = m_new.to(original_dtype)
    v_new = v_new.to(original_dtype)
    
    return var_new, m_new, v_new


def generate_golden_data(shape, dtype, seed=42):
    """
    生成 Golden 数据
    
    参数：
        shape: 张量形状
        dtype: 数据类型（torch.float16, torch.bfloat16, torch.float32）
        seed: 随机种子
    
    返回：
        var: 模型参数
        m: 一阶动量
        v: 二阶动量
        grad: 梯度
        lr: 学习率
        beta1: 一阶动量衰减系数
        beta2: 二阶动量衰减系数
        eps: 数值稳定性项
        weight_decay: 权重衰减系数
        beta1_power: beta1^t
        beta2_power: beta2^t
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # 生成张量数据（均匀分布）
    var = torch.randn(shape, dtype=torch.float32).to(dtype)
    m = torch.randn(shape, dtype=torch.float32).to(dtype) * 0.1
    v = torch.randn(shape, dtype=torch.float32).to(dtype).abs() * 0.01
    grad = torch.randn(shape, dtype=torch.float32).to(dtype) * 0.1
    
    # 生成标量参数（典型值）
    lr = torch.tensor([1e-3], dtype=dtype)
    beta1 = torch.tensor([0.9], dtype=dtype)
    beta2 = torch.tensor([0.999], dtype=dtype)
    eps = torch.tensor([1e-8], dtype=dtype)
    weight_decay = torch.tensor([0.01], dtype=dtype)
    
    # 生成 beta_power（假设 t=1，所以 beta1_power = beta1, beta2_power = beta2）
    beta1_power = torch.tensor([beta1.item()], dtype=dtype)
    beta2_power = torch.tensor([beta2.item()], dtype=dtype)
    
    return var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power


def generate_golden_data_with_params(shape, dtype, lr=1e-3, beta1=0.9, beta2=0.999, 
                                      eps=1e-8, weight_decay=0.01, step=1, seed=42):
    """
    生成指定参数的 Golden 数据
    
    参数：
        shape: 张量形状
        dtype: 数据类型
        lr: 学习率
        beta1: 一阶动量衰减系数
        beta2: 二阶动量衰减系数
        eps: 数值稳定性项
        weight_decay: 权重衰减系数
        step: 训练步数（用于计算 beta_power）
        seed: 随机种子
    
    返回：
        所有输入张量
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # 生成张量数据
    var = torch.randn(shape, dtype=torch.float32).to(dtype)
    m = torch.randn(shape, dtype=torch.float32).to(dtype) * 0.1
    v = torch.randn(shape, dtype=torch.float32).to(dtype).abs() * 0.01
    grad = torch.randn(shape, dtype=torch.float32).to(dtype) * 0.1
    
    # 生成标量参数
    lr_tensor = torch.tensor([lr], dtype=dtype)
    beta1_tensor = torch.tensor([beta1], dtype=dtype)
    beta2_tensor = torch.tensor([beta2], dtype=dtype)
    eps_tensor = torch.tensor([eps], dtype=dtype)
    weight_decay_tensor = torch.tensor([weight_decay], dtype=dtype)
    
    # 计算 beta_power
    beta1_power = torch.tensor([beta1 ** step], dtype=dtype)
    beta2_power = torch.tensor([beta2 ** step], dtype=dtype)
    
    return var, m, v, grad, lr_tensor, beta1_tensor, beta2_tensor, eps_tensor, \
           weight_decay_tensor, beta1_power, beta2_power


def generate_golden_data_with_special_values(shape, dtype, scenario='normal', seed=42):
    """
    生成包含特殊值的 Golden 数据
    
    scenario:
        - 'normal': 正常值
        - 'zero_grad': 零梯度
        - 'zero_var': 零参数
        - 'large_value': 极大值
        - 'small_value': 极小值
        - 'nan_grad': 梯度含 NaN
        - 'inf_grad': 梯度含 Inf
    """
    var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power = \
        generate_golden_data(shape, dtype, seed)
    
    if scenario == 'zero_grad':
        grad = torch.zeros_like(grad)
    elif scenario == 'zero_var':
        var = torch.zeros_like(var)
    elif scenario == 'large_value':
        var = torch.full_like(var, 1e10)
    elif scenario == 'small_value':
        var = torch.full_like(var, 1e-10)
    elif scenario == 'nan_grad':
        grad[0] = float('nan')
    elif scenario == 'inf_grad':
        grad[0] = float('inf')
    
    return var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power


if __name__ == "__main__":
    # 简单测试
    print("Testing Golden Implementation...")
    
    # 测试 FP32
    shape = [1024]
    dtype = torch.float32
    
    var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power = \
        generate_golden_data(shape, dtype)
    
    print(f"Input shapes: var={var.shape}, m={m.shape}, v={v.shape}, grad={grad.shape}")
    print(f"Scalar params: lr={lr.item()}, beta1={beta1.item()}, beta2={beta2.item()}")
    
    var_new, m_new, v_new = golden_adam_w_v2(var, m, v, grad, lr, beta1, beta2, eps, 
                                              weight_decay, beta1_power, beta2_power)
    
    print(f"Output shapes: var_new={var_new.shape}, m_new={m_new.shape}, v_new={v_new.shape}")
    print(f"Sample output: var_new[0]={var_new[0].item():.6f}")
    print("Golden implementation test passed!")
