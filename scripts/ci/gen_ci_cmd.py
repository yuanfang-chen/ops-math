#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""
根据 CI 变更文件生成构建命令

用法:
    # UT 测试模式（默认）
    python3 gen_ci_cmd.py -f changes.txt                          # 打印命令
    python3 gen_ci_cmd.py -f changes.txt --exec                   # 直接执行
    python3 gen_ci_cmd.py -f changes.txt --experimental=TRUE      # 指定 experimental 算子构建

    # CI 出包模式
    python3 gen_ci_cmd.py -f changes.txt --pkg=TRUE               # 生成出包命令
    python3 gen_ci_cmd.py -f changes.txt --pkg=TRUE --experimental=TRUE # 出包 experimental 算子

    # 示例运行模式
    python3 gen_ci_cmd.py -f changes.txt --run_example=TRUE       # 每个算子运行示例

CI用法
    # UT
    ## experimental
    bash build.sh --experimental -u -f pr_filelist.txt --cann_3rd_lib_path=/home/jenkins/opensource -j16
    ## 非experimental
    bash build.sh -u -f pr_filelist.txt --cann_3rd_lib_path=/home/jenkins/opensource -j16

    # 编译
    ## experimental
    bash build.sh --experimental -f pr_filelist.txt --cann_3rd_lib_path=/home/jenkins/opensource -j16
    ## 非experimental
    bash build.sh --pkg --jit --cann_3rd_lib_path=/home/jenkins/opensource -j16

    #examples
    ## experimental
    bash build.sh -f pr_filelist.txt --run_example --experimental
    ## 非experimental
    bash build.sh -f pr_filelist.txt --run_example

"""
import argparse
import os
import re
import subprocess
import sys

# ============================================================
# 配置常量
# ============================================================
DEFAULT_SOC = 'ascend910b'
DEFAULT_EXP_OP = 'acos'
DEFAULT_NORMAL_OP = 'is_finite'
DEFAULT_UTS = {'ophost', 'opapi', 'opkernel', 'opgraph'}

# 规则定义：pattern 匹配路径，提取对应信息
RULES = [
    # experimental 算子
    {'pattern': r'experimental/(?:math|conversion|random)/([^/]+)', 'type': 'exp_ops'},
    # 普通算子
    {'pattern': r'^(?:math|conversion|random)/([^/]+)', 'type': 'ops'},
]


def parse_changed_files(filepath):
    """解析变更文件，提取算子"""
    exp_ops, normal_ops = set(), set()

    try:
        with open(filepath) as f:
            files = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        return None

    for file_path in files:
        if file_path.endswith('.md'):
            continue

        for rule in RULES:
            m = re.search(rule['pattern'], file_path)
            if not m:
                continue

            rule_type = rule['type']
            if rule_type == 'exp_ops':
                exp_ops.add(m.group(1))
            elif rule_type == 'ops':
                normal_ops.add(m.group(1))

    return {'exp_ops': exp_ops, 'normal_ops': normal_ops}


def get_op_ut_types(op_name, files, is_experimental):
    """获取单个算子的 UT 类型和 SOC

    Returns:
        tuple: (uts, socs)
        - uts: UT 类型集合，如 {'ophost', 'opapi'}
        - socs: 该算子检测到的 SOC 集合（通过 arch35 目录），如 {'ascend950'}
    """
    uts = set()
    socs = set()

    # 算子可能的路径前缀
    prefixes = ['math/', 'conversion/', 'random/']
    if is_experimental:
        prefixes = ['experimental/math/', 'experimental/conversion/', 'experimental/random/']

    for f in files:
        # 检查文件是否属于该算子
        matched = False
        for prefix in prefixes:
            if f.startswith(f'{prefix}{op_name}/'):
                matched = True
                break

        if matched:
            # 检测 UT 类型
            if '/op_host/' in f or '/tests/ut/op_host/' in f:
                uts.add('ophost')
            if '/op_api/' in f or '/tests/ut/op_api/' in f:
                uts.add('opapi')
            if '/op_kernel/' in f or '/tests/ut/op_kernel/' in f:
                uts.add('opkernel')
            if '/op_graph/' in f or '/tests/ut/op_graph/' in f:
                uts.add('opgraph')

            # 检测该算子的 SOC（通过 arch35 目录）
            if '/arch35/' in f:
                socs.add('ascend950')

    return uts, socs


def get_op_example_types(op_name, files, is_experimental):
    """获取单个算子的示例类型

    根据 examples 目录下的文件判断：
    - 存在 test_aclnn*.cpp → eager 模式
    - 存在 test_geir*.cpp → graph 模式

    Returns:
        set: 示例类型集合，如 {'eager', 'graph'}
    """
    example_types = set()

    # 算子可能的路径前缀
    prefixes = ['math/', 'conversion/', 'random/']
    if is_experimental:
        prefixes = ['experimental/math/', 'experimental/conversion/', 'experimental/random/']

    for f in files:
        # 检查文件是否属于该算子的 examples 目录
        for prefix in prefixes:
            if f.startswith(f'{prefix}{op_name}/examples/'):
                # 检测示例类型
                if re.search(r'test_aclnn.*\.cpp$', f):
                    example_types.add('eager')
                # 待原型头文件整改后放开，否则有编译错误
                # if re.search(r'test_geir.*\.cpp$', f):
                    # example_types.add('graph')
                break

    return example_types


def make_command(op, uts, soc, cann_3rd_lib_path=None, is_experimental=False):
    """生成单个算子的构建命令"""
    cmd_parts = ['bash build.sh', '-u', '-j16']

    if is_experimental:
        cmd_parts.append('--experimental')

    cmd_parts.append(f"--ops={op}")

    # 使用检测到的 UT 类型，无则使用默认全部
    for ut in sorted(uts if uts else DEFAULT_UTS):
        cmd_parts.append(f"--{ut}")

    cmd_parts.append(f"--soc={soc}")

    if cann_3rd_lib_path:
        cmd_parts.append(f"--cann_3rd_lib_path={cann_3rd_lib_path}")

    return ' '.join(cmd_parts)


def make_merged_command(merged_ops, ut_type, soc, cann_3rd_lib_path=None, is_experimental=False):
    """生成合并后的构建命令（多个算子合并到一条命令）
    合并策略：按 (SOC, UT类型) 分组合并算子，减少命令数量

    合并规则：
    - opapi/opgraph: 只跑默认 SOC (ascend910b)，所有算子合并为一条命令
    - ophost/opkernel: 按 SOC 分组（有 arch35 变更时跑多个 SOC），同一 SOC 的算子合并
    """
    cmd_parts = ['bash build.sh', '-u', '-j16']

    if is_experimental:
        cmd_parts.append('--experimental')

    cmd_parts.append(f"--ops={merged_ops}")
    cmd_parts.append(f"--{ut_type}")
    cmd_parts.append(f"--soc={soc}")

    if cann_3rd_lib_path:
        cmd_parts.append(f"--cann_3rd_lib_path={cann_3rd_lib_path}")

    return ' '.join(cmd_parts)


def make_run_example_command(op_name, mode, is_experimental=False):
    """生成算子示例运行命令

    命令格式：bash build.sh --run_example $opname $mode cust [--experimental]

    Args:
        op_name: 算子名称
        mode: 运行模式，'eager' 或 'graph'
        is_experimental: 是否为 experimental 算子
    """
    cmd_parts = ['bash build.sh', '--run_example', op_name, mode, 'cust']
    if is_experimental:
        cmd_parts.append('--experimental')
    return ' '.join(cmd_parts)


def build_ut_commands(filepath, experimental=False, cann_3rd_lib_path=None):
    """构建 UT 命令列表

    按算子维度检测 SOC（arch35），每个算子只跑它实际支持的 SOC。

    Args:
        filepath: 变更文件路径
        experimental: 是否为 experimental 算子
        cann_3rd_lib_path: 第三方库路径
    """
    parsed = parse_changed_files(filepath)

    # 文件不存在，返回默认命令
    if parsed is None:
        default_op = DEFAULT_EXP_OP if experimental else DEFAULT_NORMAL_OP
        return [make_command(default_op, DEFAULT_UTS, DEFAULT_SOC, cann_3rd_lib_path, experimental)]

    # 读取所有文件用于按算子提取 UT 类型和 SOC
    try:
        with open(filepath) as f:
            files = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]
    except FileNotFoundError:
        files = []

    exp_ops = parsed['exp_ops']
    normal_ops = parsed['normal_ops']

    # 根据参数确定跑哪类算子
    ops = exp_ops if experimental else normal_ops
    default_op = DEFAULT_EXP_OP if experimental else DEFAULT_NORMAL_OP

    # 无变更，用默认命令
    if not ops:
        return [make_command(default_op, DEFAULT_UTS, DEFAULT_SOC, cann_3rd_lib_path, experimental)]

    # 以下为 UT 命令生成逻辑
    # 分组收集：{(soc, ut_type): set(op_names)}
    # 按算子维度检测 SOC，每个算子只跑它实际支持的 SOC
    groups = {}

    for op in ops:
        # 按算子维度获取 UT 类型和 SOC
        uts, op_socs = get_op_ut_types(op, files, experimental)

        # 该算子的 SOC 列表：默认 + 该算子检测到的 arch35
        op_socs_to_run = {DEFAULT_SOC} | op_socs

        # opapi/opgraph 不区分 SOC，只跑默认 SOC，合并所有算子
        if 'opapi' in uts:
            key = (DEFAULT_SOC, 'opapi')
            groups.setdefault(key, set()).add(op)
        if 'opgraph' in uts:
            key = (DEFAULT_SOC, 'opgraph')
            groups.setdefault(key, set()).add(op)

        # ophost/opkernel 按该算子检测到的 SOC 分组
        host_kernel_uts = uts - {'opapi', 'opgraph'}
        for ut in host_kernel_uts:
            for soc in op_socs_to_run:
                key = (soc, ut)
                groups.setdefault(key, set()).add(op)

    # 生成合并后的命令
    commands = []
    for (soc, ut_type), op_names in sorted(groups.items()):
        # 将算子列表合并为逗号分隔的字符串
        merged_ops = ','.join(sorted(op_names))
        cmd = make_merged_command(merged_ops, ut_type, soc, cann_3rd_lib_path, experimental)
        commands.append(cmd)

    return list(dict.fromkeys(commands))  # 去重保序


def build_example_commands(filepath, experimental=False):
    """构建 run_example 命令列表

    根据算子目录下的 examples 文件检测示例类型：
    - test_aclnn*.cpp → eager 模式
    - test_geir*.cpp → graph 模式（暂未放开）

    Args:
        filepath: 变更文件路径
        experimental: 是否为 experimental 算子

    示例：
        bash build.sh --run_example add_n eager cust
    """
    parsed = parse_changed_files(filepath)

    # 读取所有文件用于检测 examples 类型
    try:
        with open(filepath) as f:
            files = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]
    except FileNotFoundError:
        files = []

    exp_ops = parsed['exp_ops'] if parsed else set()
    normal_ops = parsed['normal_ops'] if parsed else set()

    # 根据参数确定跑哪类算子
    ops = exp_ops if experimental else normal_ops
    default_op = DEFAULT_EXP_OP if experimental else DEFAULT_NORMAL_OP
    is_using_default = not ops

    # 如果没有检测到算子，使用默认算子
    if is_using_default:
        ops = {default_op}

    # 生成 run_example 命令
    commands = []
    for op in sorted(ops):
        # 使用默认算子时，从文件系统搜索 examples；否则从变更文件列表搜索
        if is_using_default:
            example_types = get_op_example_types_from_fs(op, experimental)
        else:
            example_types = get_op_example_types(op, files, experimental)
        for mode in sorted(example_types):
            commands.append(make_run_example_command(op, mode, experimental))

    return commands


def get_op_example_types_from_fs(op_name, is_experimental):
    """从文件系统搜索算子的示例类型

    当使用默认算子时调用此函数，因为变更文件列表中不包含默认算子的文件。

    Returns:
        set: 示例类型集合，如 {'eager', 'graph'}
    """
    import glob

    example_types = set()

    # 算子可能的路径前缀
    if is_experimental:
        base_paths = ['experimental/math', 'experimental/conversion', 'experimental/random']
    else:
        base_paths = ['math', 'conversion', 'random']

    for base_path in base_paths:
        pattern = f"{base_path}/{op_name}/examples/test_aclnn*.cpp"
        matches = glob.glob(pattern)
        if matches:
            example_types.add('eager')
        # 待原型头文件整改后放开
        # pattern = f"{base_path}/{op_name}/examples/test_geir*.cpp"
        # matches = glob.glob(pattern)
        # if matches:
        #     example_types.add('graph')

    return example_types


def make_package_command(merged_ops, cann_3rd_lib_path=None, is_experimental=False):
    """生成出包构建命令

    命令格式：bash build.sh --pkg -j16 --ops=op1,op2

    Args:
        merged_ops: 合并后的算子列表字符串，如 "op1,op2,op3"
        cann_3rd_lib_path: 可选的第三方库路径
        is_experimental: 是否为 experimental 算子
    """
    cmd_parts = ['bash build.sh', '--pkg', '-j16']

    if is_experimental:
        cmd_parts.append('--experimental')

    cmd_parts.append(f"--ops={merged_ops}")

    if cann_3rd_lib_path:
        cmd_parts.append(f"--cann_3rd_lib_path={cann_3rd_lib_path}")

    return ' '.join(cmd_parts)


def build_package_commands(filepath, experimental=False, cann_3rd_lib_path=None):
    """构建出包命令列表

    出包模式特点：
    - 不区分 UT 类型和 SOC
    - 所有算子合并到一条命令

    Args:
        filepath: 变更文件路径
        experimental: 是否为 experimental 算子
        cann_3rd_lib_path: 第三方库路径

    示例：
        bash build.sh --pkg -j16 --ops=op1,op2,op3
    """
    parsed = parse_changed_files(filepath)

    # 文件不存在，返回默认命令（根据 experimental 参数选择默认算子）
    if parsed is None:
        default_op = DEFAULT_EXP_OP if experimental else DEFAULT_NORMAL_OP
        return [make_package_command(default_op, cann_3rd_lib_path, experimental)]

    exp_ops = parsed['exp_ops']
    normal_ops = parsed['normal_ops']

    # 根据参数确定跑哪类算子
    ops = exp_ops if experimental else normal_ops
    default_op = DEFAULT_EXP_OP if experimental else DEFAULT_NORMAL_OP

    # 无变更，用默认命令
    if not ops:
        return [make_package_command(default_op, cann_3rd_lib_path, experimental)]

    # 所有算子合并到一条命令
    merged_ops = ','.join(sorted(ops))
    cmd = make_package_command(merged_ops, cann_3rd_lib_path, experimental)

    return [cmd]


def main():
    parser = argparse.ArgumentParser(description='根据 CI 变更文件生成构建命令')
    parser.add_argument('-f', '--file', required=True, help='变更文件列表 必选参数')
    parser.add_argument('--exec', action='store_true', help='直接执行生成的命令 可选参数')
    parser.add_argument('--experimental', choices=['TRUE', 'FALSE'], default='FALSE',
                        help='可选参数 默认FALSE TRUE表示跑experimental目录下的用例 检测不到算子跑默认experimental目录下的acos算子 '
                             'FALSE表示跑基本算子的用例 检查不到算子跑math目录下的is_finite 是否指定 experimental 算子构建 (TRUE/FALSE)')
    parser.add_argument('--pkg', choices=['TRUE', 'FALSE'], default='FALSE',
                        help='是否生成出包命令 (TRUE/FALSE) 可选参数 默认是FALSE TRUE表示对涉及变更的算子打自定义算子包 '
                             'FALSE 不打包 只跑UT')
    parser.add_argument('--run_example', choices=['TRUE', 'FALSE'], default='FALSE',
                        help='是否生成 run_example 命令 (TRUE/FALSE) 可选参数 默认FALSE TRUE表示每个算子运行示例')
    parser.add_argument('--cann_3rd_lib_path', help='可选参数 CANN third party lib path')
    args = parser.parse_args()

    # --pkg 模式下忽略 --experimental 参数（出包不需要区分）
    if args.pkg == 'TRUE' and args.experimental == 'TRUE':
        args.experimental = 'FALSE'

    # 根据模式选择不同的命令生成函数
    if args.run_example == 'TRUE':
        commands = build_example_commands(args.file, args.experimental == 'TRUE')
    elif args.pkg == 'TRUE':
        commands = build_package_commands(args.file, args.experimental == 'TRUE', args.cann_3rd_lib_path)
    else:
        commands = build_ut_commands(args.file, args.experimental == 'TRUE', args.cann_3rd_lib_path)

    # 打印生成的命令
    print(f"生成 {len(commands)} 条命令:", flush=True)
    for cmd in commands:
        print(f"  {cmd}", flush=True)
    print(flush=True)

    if args.exec:
        for cmd in commands:
            print(f"执行: {cmd}", flush=True)
            result = subprocess.run(cmd, shell=True)
            if result.returncode != 0:
                print(f"命令失败: {cmd} (返回码: {result.returncode})", flush=True)
                sys.exit(result.returncode)
            else:
                print(f"命令成功: {cmd}", flush=True)


if __name__ == '__main__':
    main()