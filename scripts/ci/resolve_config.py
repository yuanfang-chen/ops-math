#!/usr/bin/env python3
"""
解析 CI 变更文件并生成 build.sh 命令

用法:
    python3 resolve_config.py -f changes.txt           # 打印命令
    python3 resolve_config.py -f changes.txt --exec    # 直接执行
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

# 规则定义：pattern 匹配路径，提取对应信息
RULES = [
    # experimental 算子
    {'pattern': r'experimental/(?:math|conversion|random)/([^/]+)', 'type': 'exp_ops'},
    # 普通算子
    {'pattern': r'^(?:math|conversion|random)/([^/]+)', 'type': 'ops'},
    # UT 类型
    {'pattern': r'/op_host/|/tests/ut/op_host/', 'type': 'ut', 'value': 'ophost'},
    {'pattern': r'/op_api/|/tests/ut/op_api/', 'type': 'ut', 'value': 'opapi'},
    {'pattern': r'/op_kernel/|/tests/ut/op_kernel/', 'type': 'ut', 'value': 'opkernel'},
    {'pattern': r'/op_graph/|/tests/ut/op_graph/', 'type': 'ut', 'value': 'opgraph'},
    # SOC：arch35 目录变更需要跑 ascend950
    {'pattern': r'/arch35/', 'type': 'soc', 'value': 'ascend950'},
]


def parse_changed_files(filepath):
    """解析变更文件，提取算子、UT类型、SOC"""
    exp_ops, normal_ops, uts, socs = set(), set(), set(), set()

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
            elif rule_type == 'ut':
                uts.add(rule['value'])
            elif rule_type == 'soc':
                socs.add(rule['value'])

    return {'exp_ops': exp_ops, 'normal_ops': normal_ops, 'uts': uts, 'socs': socs}


def make_command(ops, socs, uts, cann_3rd_lib_path=None, is_experimental=False):
    """生成构建命令"""
    cmd_parts = ['bash build.sh', '-u', '-j16']

    if is_experimental:
        cmd_parts.append('--experimental')

    cmd_parts.append(f"--ops={','.join(sorted(ops))}")

    for ut in sorted(uts):
        cmd_parts.append(f"--{ut}")

    if cann_3rd_lib_path:
        cmd_parts.append(f"--cann_3rd_lib_path={cann_3rd_lib_path}")

    for soc in sorted(socs):
        yield ' '.join(cmd_parts + [f"--soc={soc}"])


def build_commands(filepath, cann_3rd_lib_path=None):
    """构建 build.sh 命令列表"""
    parsed = parse_changed_files(filepath)

    # 文件不存在，返回默认命令
    if parsed is None:
        cmd = f'bash build.sh -u --ops={DEFAULT_NORMAL_OP} --soc={DEFAULT_SOC}'
        if cann_3rd_lib_path:
            cmd += f' --cann_3rd_lib_path={cann_3rd_lib_path}'
        return [cmd]

    exp_ops = parsed['exp_ops']
    normal_ops = parsed['normal_ops']
    uts = parsed['uts']
    # 默认跑 ascend910b，有 arch35 变更要增加跑 ascend950
    socs = {DEFAULT_SOC} | parsed['socs']

    commands = []

    # experimental 算子命令
    if exp_ops:
        commands.extend(make_command(exp_ops, socs, uts, cann_3rd_lib_path, is_experimental=True))
    else:
        # 没有 exp 算子变更，跑默认 exp 算子
        commands.extend(make_command({DEFAULT_EXP_OP}, socs, uts, cann_3rd_lib_path, is_experimental=True))

    # 普通算子命令
    if normal_ops:
        commands.extend(make_command(normal_ops, socs, uts, cann_3rd_lib_path, is_experimental=False))
    else:
        # 没有 normal 算子变更，跑默认 normal 算子
        commands.extend(make_command({DEFAULT_NORMAL_OP}, socs, uts, cann_3rd_lib_path, is_experimental=False))

    return commands


def main():
    parser = argparse.ArgumentParser(description='解析变更文件生成 build.sh 命令')
    parser.add_argument('-f', '--file', required=True, help='变更文件列表')
    parser.add_argument('--exec', action='store_true', help='直接执行生成的命令')
    parser.add_argument('--cann_3rd_lib_path', help='CANN third party lib path')
    args = parser.parse_args()

    commands = build_commands(args.file, args.cann_3rd_lib_path)

    if args.exec:
        for cmd in commands:
            print(f"执行: {cmd}")
            result = subprocess.run(cmd, shell=True)
            if result.returncode != 0:
                print(f"命令失败: {cmd} (返回码: {result.returncode})")
                sys.exit(result.returncode)
    else:
        for cmd in commands:
            print(cmd)


if __name__ == '__main__':
    main()