#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ReduceSumWithoutNone ST 测试执行脚本
用于批量执行测试用例并生成报告
"""

import subprocess
import sys
import os
import csv
from typing import List, Dict
import time


def run_single_test(test_binary: str, timeout: int = 120) -> bool:
    """
    运行单个测试
    
    Args:
        test_binary: 测试可执行文件路径
        timeout: 超时时间（秒）
    
    Returns:
        是否通过
    """
    try:
        result = subprocess.run(
            [test_binary],
            timeout=timeout,
            capture_output=True,
            text=True
        )
        
        # 检查返回码
        if result.returncode == 0:
            print(result.stdout)
            return True
        else:
            print(f"测试失败！")
            print(result.stdout)
            print(result.stderr)
            return False
    
    except subprocess.TimeoutExpired:
        print(f"测试超时（{timeout}秒）！")
        return False
    except Exception as e:
        print(f"测试执行异常：{e}")
        return False


def run_st_tests(test_dir: str, use_mock: bool = True) -> bool:
    """
    运行 ST 测试
    
    Args:
        test_dir: 测试目录
        use_mock: 是否使用 Mock 模式
    
    Returns:
        是否全部通过
    """
    print("=" * 60)
    print("ReduceSumWithoutNone ST 测试执行")
    print("=" * 60)
    
    # 设置环境变量
    if "ASCEND_HOME_PATH" not in os.environ:
        if "ASCEND_INSTALL_PATH" in os.environ:
            os.environ["ASCEND_HOME_PATH"] = os.environ["ASCEND_INSTALL_PATH"]
        else:
            os.environ["ASCEND_HOME_PATH"] = "/usr/local/Ascend/cann"
    
    # 切换到测试目录
    os.chdir(test_dir)
    
    # 清理旧构建
    if os.path.exists("build"):
        subprocess.run(["rm", "-rf", "build"], check=True)
    
    # 创建构建目录
    os.makedirs("build", exist_ok=True)
    os.chdir("build")
    
    # 编译
    print("\n========================================")
    print("编译 ST 测试")
    print("========================================")
    
    cmake_cmd = [
        "cmake", "../",
        "-DCMAKE_CXX_COMPILER=g++",
        "-DCMAKE_SKIP_RPATH=TRUE",
        f"-DUSE_MOCK={'ON' if use_mock else 'OFF'}"
    ]
    
    result = subprocess.run(cmake_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("CMake 配置失败！")
        print(result.stdout)
        print(result.stderr)
        return False
    
    result = subprocess.run(["make"], capture_output=True, text=True)
    if result.returncode != 0:
        print("编译失败！")
        print(result.stdout)
        print(result.stderr)
        return False
    
    print("编译成功！")
    
    # 运行测试
    print("\n========================================")
    print(f"运行 ST 测试（{'Mock' if use_mock else 'Real'} 模式）")
    print("========================================")
    
    test_binary = "bin/test_aclnn_reduce_sum_without_none"
    if not os.path.exists(test_binary):
        print(f"测试可执行文件不存在：{test_binary}")
        return False
    
    start_time = time.time()
    passed = run_single_test(test_binary)
    end_time = time.time()
    
    print(f"\n测试耗时：{end_time - start_time:.2f} 秒")
    
    return passed


def main():
    """主函数"""
    # 获取测试目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 默认使用 Mock 模式
    use_mock = True
    
    # 检查命令行参数
    if len(sys.argv) > 1:
        if sys.argv[1] == "--real":
            use_mock = False
        elif sys.argv[1] == "--mock":
            use_mock = True
        else:
            print(f"用法：{sys.argv[0]} [--mock|--real]")
            print("  --mock: 使用 Mock 模式（默认）")
            print("  --real: 使用真实 NPU 模式")
            sys.exit(1)
    
    # 运行测试
    passed = run_st_tests(script_dir, use_mock)
    
    # 输出结果
    print("\n" + "=" * 60)
    if passed:
        print("✓ 所有测试通过！")
        print("=" * 60)
        sys.exit(0)
    else:
        print("✗ 存在失败的测试！")
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()
