#!/usr/bin/env python3
"""
根据 CI 变更文件生成 UT 构建命令

用法:
    python3 gen_ut_cmd.py -f changes.txt                          # 打印命令
    python3 gen_ut_cmd.py -f changes.txt --exec                   # 直接执行
    python3 gen_ut_cmd.py -f changes.txt --experimental=TRUE      # 指定 experimental 算子构建
    python3 gen_ut_cmd.py -f changes.txt --cann_3rd_lib_path=/path/to/3rd  # 指定第三方库路径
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
DEFAULT_UTS = {'ophost', 'opapi', 'opkernel'}

# 规则定义：pattern 匹配路径，提取对应信息
RULES = [
    # experimental 算子
    {'pattern': r'experimental/(?:math|conversion|random)/([^/]+)', 'type': 'exp_ops'},
    # 普通算子
    {'pattern': r'^(?:math|conversion|random)/([^/]+)', 'type': 'ops'},
    # SOC：arch35 目录变更需要跑 ascend950
    {'pattern': r'/arch35/', 'type': 'soc', 'value': 'ascend950'},
]


def parse_changed_files(filepath):
    """解析变更文件，提取算子、SOC"""
    exp_ops, normal_ops, socs = set(), set(), set()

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
            elif rule_type == 'soc':
                socs.add(rule['value'])

    return {'exp_ops': exp_ops, 'normal_ops': normal_ops, 'socs': socs}


def get_op_ut_types(op_name, files, is_experimental):
    """获取单个算子的 UT 类型"""
    uts = set()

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
            # TODO: opgraph 暂不支持，后续放开
            # if '/op_graph/' in f or '/tests/ut/op_graph/' in f:
            #     uts.add('opgraph')

    return uts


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


def make_default_command(op, is_experimental, cann_3rd_lib_path=None):
    """生成默认构建命令"""
    return make_command(op, DEFAULT_UTS, DEFAULT_SOC, cann_3rd_lib_path, is_experimental)


def build_commands(filepath, experimental=False, cann_3rd_lib_path=None):
    """构建 build.sh 命令列表，每个算子生成独立命令"""
    parsed = parse_changed_files(filepath)

    # 文件不存在，返回默认命令
    if parsed is None:
        return [make_default_command(DEFAULT_NORMAL_OP, False, cann_3rd_lib_path)]

    # 读取所有文件用于按算子提取 UT 类型
    try:
        with open(filepath) as f:
            files = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]
    except FileNotFoundError:
        files = []

    exp_ops = parsed['exp_ops']
    normal_ops = parsed['normal_ops']
    socs = {DEFAULT_SOC} | parsed['socs']

    # 根据参数确定跑哪类算子
    ops = exp_ops if experimental else normal_ops
    default_op = DEFAULT_EXP_OP if experimental else DEFAULT_NORMAL_OP

    commands = []
    if ops:
        # 每个算子生成独立命令
        for op in sorted(ops):
            uts = get_op_ut_types(op, files, experimental)
            for soc in sorted(socs):
                commands.append(make_command(op, uts, soc, cann_3rd_lib_path, experimental))
    else:
        # 无变更，用默认命令
        commands = [make_default_command(default_op, experimental, cann_3rd_lib_path)]

    return list(dict.fromkeys(commands))  # 去重保序


def main():
    parser = argparse.ArgumentParser(description='根据 CI 变更文件生成 UT 构建命令')
    parser.add_argument('-f', '--file', required=True, help='变更文件列表')
    parser.add_argument('--exec', action='store_true', help='直接执行生成的命令')
    parser.add_argument('--experimental', choices=['TRUE', 'FALSE'], default='FALSE', help='是否指定 experimental 算子构建 (TRUE/FALSE)')
    parser.add_argument('--cann_3rd_lib_path', help='CANN third party lib path')
    args = parser.parse_args()

    commands = build_commands(args.file, args.experimental == 'TRUE', args.cann_3rd_lib_path)

    # 打印生成的命令
    print(f"生成 {len(commands)} 条命令:")
    for cmd in commands:
        print(f"  {cmd}")
    print()

    if args.exec:
        for cmd in commands:
            print(f"执行: {cmd}")
            result = subprocess.run(cmd, shell=True)
            if result.returncode != 0:
                print(f"命令失败: {cmd} (返回码: {result.returncode})")
                sys.exit(result.returncode)


if __name__ == '__main__':
    main()