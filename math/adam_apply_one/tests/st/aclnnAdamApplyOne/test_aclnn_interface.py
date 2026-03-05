#!/usr/bin/env python3
"""
AdamApplyOne 算子 aclnn 接口测试
直接测试 aclnn 接口调用，不依赖 golden 数据
"""

import numpy as np
import sys
import os

# 添加测试框架路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '..',
                     'tests', 'ut', 'common'))

try:
    import acl
    import aclnn
    import gtest
except ImportError as e:
    print(f"错误: 无法导入 acl 或 aclnn 模块")
    print(f"请确保已安装 CANN 工具包并设置了环境变量")
    print(f"导入错误: {e}")
    sys.exit(1)

def test_aclnn_interface():
    """测试 aclnn 接口调用"""
    print("=" * 60)
    print("AdamApplyOne aclnn 接口测试")
    print("=" * 60)

    # 初始化 ACL
    ret = acl.init()
    if ret != 0:
        print(f"ACL 初始化失败: {ret}")
        return False
    print("✓ ACL 初始化成功")

    # 创建 stream
    stream = acl.create_stream()
    print("✓ Stream 创建成功")

    # 创建测试数据（简单场景）
    print("\n创建测试数据...")
    shape = [1024, 1024]  # 2D shape
    data_type = np.float32

    # 创建输入 tensor
    input0 = np.random.uniform(-1.0, 1.0, shape).astype(data_type)
    input1 = np.random.uniform(-1.0, 1.0, shape).astype(data_type)
    input2 = np.random.uniform(-1.0, 1.0, shape).astype(data_type)
    input3 = np.random.uniform(-1.0, 1.0, shape).astype(data_type)
    input4 = np.random.uniform(-1.0, 1.0, shape).astype(data_type)
    mul0_x = np.array([0.9], dtype=data_type)  # 标量
    mul1_x = np.array([0.999], dtype=data_type)  # 标量
    mul2_x = np.array([0.999], dtype=data_type)  # 标量
    mul3_x = np.array([0.999], dtype=data_type)  # 标量
    add2_y = np.array([1e-8], dtype=data_type)  # 标量

    print(f"  input0 shape: {input0.shape}, dtype: {input0.dtype}")
    print(f"  input1 shape: {input1.shape}, dtype: {input1.dtype}")
    print(f"  input2 shape: {input2.shape}, dtype: {input2.dtype}")
    print(f"  input3 shape: {input3.shape}, dtype: {input3.dtype}")
    print(f"  input4 shape: {input4.shape}, dtype: {input4.dtype}")
    print(f"  mul0_x: {mul0_x}")
    print(f"  mul1_x: {mul1_x}")
    print(f"  mul2_x: {mul2_x}")
    print(f"  mul3_x: {mul3_x}")
    print(f"  add2_y: {add2_y}")

    # 创建输出 tensor
    output0 = np.zeros(shape, dtype=data_type)
    output1 = np.zeros(shape, dtype=data_type)
    output2 = np.zeros(shape, dtype=data_type)

    print("\n创建 ACL tensor...")
    try:
        # 创建输入 tensor
        input0_tensor = acl.create_tensor(input0)
        input1_tensor = acl.create_tensor(input1)
        input2_tensor = acl.create_tensor(input2)
        input3_tensor = acl.create_tensor(input3)
        input4_tensor = acl.create_tensor(input4)
        mul0_x_tensor = acl.create_tensor(mul0_x)
        mul1_x_tensor = acl.create_tensor(mul1_x)
        mul2_x_tensor = acl.create_tensor(mul2_x)
        mul3_x_tensor = acl.create_tensor(mul3_x)
        add2_y_tensor = acl.create_tensor(add2_y)

        # 创建输出 tensor
        output0_tensor = acl.create_tensor(output0)
        output1_tensor = acl.create_tensor(output1)
        output2_tensor = acl.create_tensor(output2)

        print("✓ ACL tensor 创建成功")

        # 调用 aclnnAdamApplyOneGetWorkspaceSize
        print("\n调用 aclnnAdamApplyOneGetWorkspaceSize...")
        workspace_size, executor = aclnn.adam_apply_one_get_workspace_size(
            input0_tensor, input1_tensor, input2_tensor, input3_tensor, input4_tensor,
            mul0_x_tensor, mul1_x_tensor, mul2_x_tensor, mul3_x_tensor, add2_y_tensor,
            output0_tensor, output1_tensor, output2_tensor
        )

        if workspace_size == 0 or executor is None:
            print("✗ aclnnAdamApplyOneGetWorkspaceSize 调用失败")
            return False

        print(f"✓ Workspace size: {workspace_size}")

        # 调用 aclnnAdamApplyOne
        print("\n调用 aclnnAdamApplyOne...")
        ret = aclnn.adam_apply_one(workspace_size, executor, stream)

        if ret != 0:
            print(f"✗ aclnnAdamApplyOne 执行失败: {ret}")
            return False

        print("✓ aclnnAdamApplyOne 执行成功")

        # 获取输出数据
        print("\n获取输出数据...")
        output0_result = acl.get_tensor_data(output0_tensor)
        output1_result = acl.get_tensor_data(output1_tensor)
        output2_result = acl.get_tensor_data(output2_tensor)

        print(f"  output0 shape: {output0_result.shape}, dtype: {output0_result.dtype}")
        print(f"  output1 shape: {output1_result.shape}, dtype: {output1_result.dtype}")
        print(f"  output2 shape: {output2_result.shape}, dtype: {output2_result.dtype}")

        # 验证输出数据
        print("\n验证输出数据...")
        # 检查输出数据是否为空
        if np.all(output0_result == 0) and np.all(output1_result == 0) and np.all(output2_result == 0):
            print("⚠️  输出数据全为 0，可能存在问题")
            return False

        # 检查输出数据是否为 NaN
        if np.any(np.isnan(output0_result)) or np.any(np.isnan(output1_result)) or np.any(np.isnan(output2_result)):
            print("⚠️  输出数据包含 NaN，可能存在问题")
            return False

        print("✓ 输出数据验证通过")

        return True

    except Exception as e:
        print(f"✗ 测试过程中发生异常: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        # 清理资源
        print("\n清理资源...")
        acl.destroy_stream(stream)
        acl.finalize()
        print("✓ 资源清理完成")

def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("AdamApplyOne aclnn 接口测试")
    print("=" * 60)
    print("\n注意：此测试仅验证 aclnn 接口调用，不验证计算正确性")
    print("      计算正确性需要使用 golden 数据进行精度比对")
    print()

    success = test_aclnn_interface()

    print("\n" + "=" * 60)
    if success:
        print("✓ aclnn 接口测试通过")
        print("=" * 60)
        sys.exit(0)
    else:
        print("✗ aclnn 接口测试失败")
        print("=" * 60)
        sys.exit(1)

if __name__ == '__main__':
    main()
