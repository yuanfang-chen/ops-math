"""
测试数据生成脚本：生成 Phase 1 测试用例数据

生成策略：
- 固定随机种子，确保可重复性
- 生成符合 AdamW 算法特性的数据分布
- 保存为 .npy 文件，供 C++ 和 Python 测试使用
"""
import numpy as np
import pickle
from pathlib import Path
from typing import Dict, List, Tuple
from pytorch_reference import apply_adam_w_pytorch


def generate_random_tensor(shape: Tuple[int, ...], dtype: str, seed: int) -> np.ndarray:
    """
    生成随机张量数据
    
    参数:
        shape: 张量形状
        dtype: 数据类型（'float32', 'float16', 'bfloat16'）
        seed: 随机种子
    
    返回:
        tensor: 随机生成的张量
    """
    np.random.seed(seed)
    
    # 根据数据类型选择生成范围
    if dtype == 'float32':
        # float32: 使用标准正态分布
        tensor = np.random.randn(*shape).astype(np.float32)
    elif dtype == 'float16':
        # float16: 避免数值溢出，使用较小的范围
        tensor = (np.random.randn(*shape) * 0.1).astype(np.float16)
    elif dtype == 'bfloat16':
        # bfloat16: 数值范围较大，可以使用标准正态分布
        tensor = np.random.randn(*shape).astype(np.float32)  # 先生成 float32
        # 转换为 bfloat16（NumPy 没有原生 bfloat16，用 float32 代替）
        # 在实际 NPU 测试时，需要转换
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    
    return tensor


def generate_test_case(
    shape: Tuple[int, ...],
    dtype: str,
    lr: float,
    beta1: float,
    beta2: float,
    weight_decay: float,
    epsilon: float,
    amsgrad: bool,
    maximize: bool,
    seed: int = 42,
    case_name: str = ""
) -> Dict:
    """
    生成测试用例数据
    
    参数:
        shape: 张量形状
        dtype: 数据类型
        lr: 学习率
        beta1: 一阶动量衰减率
        beta2: 二阶动量衰减率
        weight_decay: 权重衰减系数
        epsilon: 数值稳定性常数
        amsgrad: 是否使用 AMSGrad
        maximize: 是否最大化
        seed: 随机种子
        case_name: 用例名称
    
    返回:
        test_case: 包含输入、参数、参考输出的测试用例
    """
    print(f"Generating test case: {case_name or 'unnamed'}")
    print(f"  Shape: {shape}, dtype: {dtype}")
    print(f"  Params: lr={lr}, beta1={beta1}, beta2={beta2}, "
          f"weight_decay={weight_decay}, epsilon={epsilon}")
    print(f"  Flags: amsgrad={amsgrad}, maximize={maximize}")
    
    # 生成随机输入
    var = generate_random_tensor(shape, dtype, seed)
    m = generate_random_tensor(shape, dtype, seed + 1) * 0.1  # 动量初始值较小
    v = np.abs(generate_random_tensor(shape, dtype, seed + 2)) * 0.01  # 二阶动量初始值为正且较小
    grad = generate_random_tensor(shape, dtype, seed + 3) * 0.1  # 梯度初始值较小
    
    # max_grad_norm（仅 AMSGrad 需要）
    if amsgrad:
        max_grad_norm = np.abs(generate_random_tensor(shape, dtype, seed + 4)) * 0.01
    else:
        max_grad_norm = None
    
    # step（迭代步数，初始值为 0，表示第 1 次迭代）
    step = np.array([0], dtype=np.int64)
    
    # 计算 PyTorch 参考结果
    ref_result = apply_adam_w_pytorch(
        var.copy(), m.copy(), v.copy(), grad.copy(), step.copy(),
        lr, beta1, beta2, epsilon, weight_decay,
        amsgrad, maximize, max_grad_norm.copy() if max_grad_norm is not None else None
    )
    
    # 构建测试用例
    test_case = {
        'case_name': case_name,
        'input': {
            'var': var,
            'm': m,
            'v': v,
            'grad': grad,
            'step': step,
        },
        'params': {
            'lr': lr,
            'beta1': beta1,
            'beta2': beta2,
            'weight_decay': weight_decay,
            'epsilon': epsilon,
            'amsgrad': amsgrad,
            'maximize': maximize,
        },
        'ref_output': ref_result,
    }
    
    if max_grad_norm is not None:
        test_case['input']['max_grad_norm'] = max_grad_norm
    
    print(f"  ✓ Test case generated successfully")
    
    return test_case


def generate_phase1_test_cases() -> List[Dict]:
    """
    生成 Phase 1 测试用例
    
    测试范围（根据测试设计文档 7.1 Phase 1 测试）：
    1. 基础 shape (1024,) + float32
    2. 标准 AdamW 参数组合
    3. maximize 模式
    4. AMSGrad 模式
    """
    test_cases = []
    
    # 1. 基础更新（标准 AdamW）
    test_cases.append(generate_test_case(
        shape=(1024,),
        dtype='float32',
        lr=0.001,
        beta1=0.9,
        beta2=0.999,
        weight_decay=0.01,
        epsilon=1e-8,
        amsgrad=False,
        maximize=False,
        seed=42,
        case_name="L0-FUNC-001_basic_adam_w_fp32_1d"
    ))
    
    # 2. maximize 模式
    test_cases.append(generate_test_case(
        shape=(1024,),
        dtype='float32',
        lr=0.001,
        beta1=0.9,
        beta2=0.999,
        weight_decay=0.01,
        epsilon=1e-8,
        amsgrad=False,
        maximize=True,
        seed=43,
        case_name="L0-FUNC-005_maximize_fp32"
    ))
    
    # 3. AMSGrad 模式
    test_cases.append(generate_test_case(
        shape=(1024,),
        dtype='float32',
        lr=0.001,
        beta1=0.9,
        beta2=0.999,
        weight_decay=0.01,
        epsilon=1e-8,
        amsgrad=True,
        maximize=False,
        seed=44,
        case_name="L0-FUNC-006_amsgrad_fp32"
    ))
    
    # 4. maximize + AMSGrad（Phase 1 可选，Phase 2 添加更多）
    test_cases.append(generate_test_case(
        shape=(1024,),
        dtype='float32',
        lr=0.001,
        beta1=0.9,
        beta2=0.999,
        weight_decay=0.01,
        epsilon=1e-8,
        amsgrad=True,
        maximize=True,
        seed=45,
        case_name="L0-FUNC-007_maximize_amsgrad_fp32"
    ))
    
    return test_cases


def save_test_cases(test_cases: List[Dict], output_dir: str):
    """
    保存测试用例到文件
    
    参数:
        test_cases: 测试用例列表
        output_dir: 输出目录
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 保存为 pickle 文件（Python 测试使用）
    with open(output_path / 'test_cases_phase1.pkl', 'wb') as f:
        pickle.dump(test_cases, f)
    
    # 保存每个用例的 .npy 文件（C++ 测试使用）
    for case in test_cases:
        case_name = case['case_name']
        case_dir = output_path / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存输入数据
        for key, value in case['input'].items():
            np.save(case_dir / f'{key}.npy', value)
        
        # 保存参数（作为标量）
        with open(case_dir / 'params.txt', 'w') as f:
            for key, value in case['params'].items():
                f.write(f'{key}={value}\n')
        
        # 保存参考输出
        for key, value in case['ref_output'].items():
            np.save(case_dir / f'ref_{key}.npy', value)
    
    print(f"✓ Test cases saved to {output_path}")


def main():
    """主函数"""
    print("=" * 80)
    print("Phase 1 Test Data Generation")
    print("=" * 80)
    
    # 生成测试用例
    test_cases = generate_phase1_test_cases()
    
    # 保存测试用例
    output_dir = Path(__file__).parent / 'test_data'
    save_test_cases(test_cases, str(output_dir))
    
    # 统计信息
    print("\n" + "=" * 80)
    print("Summary:")
    print(f"  Total test cases: {len(test_cases)}")
    print(f"  Test cases saved to: {output_dir}")
    print("=" * 80)
    
    # 打印用例列表
    print("\nTest Case List:")
    for i, case in enumerate(test_cases, 1):
        print(f"  {i}. {case['case_name']}")


if __name__ == '__main__':
    main()
