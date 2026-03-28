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
# 映射规则
# ============================================================
RULES = [
    # experimental 算子: 路径 → 算子名 (单独标记)
    (r'experimental/(?:math|conversion|random)/([^/]+)', 'exp_ops'),
    # 普通算子: 路径 → 算子名
    (r'^(?:math|conversion|random)/([^/]+)', 'ops'),
    # UT: 路径 → UT 类型
    (r'/op_host/|/tests/ut/op_host/', 'ut', 'ophost'),
    (r'/op_api/|/tests/ut/op_api/', 'ut', 'opapi'),
    (r'/op_kernel/|/tests/ut/op_kernel/', 'ut', 'opkernel'),
    (r'/op_graph/|/tests/ut/op_graph/', 'ut', 'opgraph'),
    # SoC: 路径 → 芯片类型
    (r'/arch35/', 'soc', 'ascend950'),
    (r'/arch32/', 'soc', 'ascend910b'),
]

# arch 目录 → SoC 映射
ARCH_TO_SOC = {
    'arch35': 'ascend950',
    'arch32': 'ascend910b',
}


def detect_op_supported_socs(op_name, is_experimental=False):
    """检测算子支持的 SoC 列表"""
    # 检查所有可能的算子目录
    possible_paths = []
    if is_experimental:
        possible_paths.append(f'experimental/math/{op_name}/op_host')
    else:
        # 检查 math、conversion、random 三个目录
        possible_paths.extend([
            f'math/{op_name}/op_host',
            f'conversion/{op_name}/op_host',
            f'random/{op_name}/op_host',
        ])

    socs = []
    for base_path in possible_paths:
        if os.path.exists(base_path):
            for item in os.listdir(base_path):
                if item in ARCH_TO_SOC:
                    socs.append(ARCH_TO_SOC[item])

    return socs if socs else ['ascend910b']  # 默认


def parse_changed_files(filepath):
    """解析变更文件，分别提取 experimental 和普通算子"""
    exp_ops, normal_ops, uts, socs = set(), set(), set(), set()

    try:
        with open(filepath) as f:
            files = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        return None, None, None, None

    for f in files:
        # 忽略 .md 文件
        if f.endswith('.md'):
            continue
        for rule in RULES:
            m = re.search(rule[0], f)
            if m:
                if rule[1] == 'exp_ops':
                    exp_ops.add(m.group(1))
                elif rule[1] == 'ops':
                    normal_ops.add(m.group(1))
                elif rule[1] == 'ut':
                    uts.add(rule[2])
                elif rule[1] == 'soc':
                    socs.add(rule[2])

    return exp_ops, normal_ops, uts, socs


def build_commands(filepath):
    """构建 build.sh 命令（可能多条）"""
    commands = []

    exp_ops, normal_ops, detected_uts, detected_socs = parse_changed_files(filepath)

    if exp_ops is None:
        return ['bash build.sh -u --ops=is_finite --soc=ascend910b']

    # 1. experimental 算子命令
    if exp_ops:
        exp_socs = set(detected_socs)
        if not exp_socs:
            for op in exp_ops:
                exp_socs.update(detect_op_supported_socs(op, is_experimental=True))
        if not exp_socs:
            exp_socs = {'ascend910b'}

        for soc in sorted(exp_socs):
            cmd = ['bash build.sh', '-u', '--experimental', f"--ops={','.join(sorted(exp_ops))}"]
            for ut in sorted(detected_uts):
                cmd.append(f"--{ut}")
            cmd.append(f"--soc={soc}")
            commands.append(' '.join(cmd))

    # 2. 普通算子命令
    if normal_ops:
        normal_socs = set(detected_socs)
        if not normal_socs:
            for op in normal_ops:
                normal_socs.update(detect_op_supported_socs(op, is_experimental=False))
        if not normal_socs:
            normal_socs = {'ascend910b'}

        for soc in sorted(normal_socs):
            cmd = ['bash build.sh', '-u', f"--ops={','.join(sorted(normal_ops))}"]
            for ut in sorted(detected_uts):
                cmd.append(f"--{ut}")
            cmd.append(f"--soc={soc}")
            commands.append(' '.join(cmd))

    # 3. 没有任何算子变更，使用默认算子
    if not exp_ops and not normal_ops:
        commands.append('bash build.sh -u --experimental --ops=acos --soc=ascend910b')
        commands.append('bash build.sh -u --ops=is_finite --soc=ascend910b')

    return commands


def main():
    parser = argparse.ArgumentParser(description='解析变更文件生成 build.sh 命令')
    parser.add_argument('-f', '--file', required=True, help='变更文件列表')
    parser.add_argument('--exec', action='store_true', help='直接执行生成的命令')
    args = parser.parse_args()

    commands = build_commands(args.file)

    if args.exec:
        # 直接执行命令，日志重定向到当前目录
        log_file = 'build_log.txt'
        with open(log_file, 'w') as log:
            for cmd in commands:
                log.write(f"\n{'='*60}\n")
                log.write(f"[执行] {cmd}\n")
                log.write(f"{'='*60}\n")
                print(f"执行: {cmd}")
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
                log.write(result.stdout)
                if result.stderr:
                    log.write(f"[stderr]\n{result.stderr}")
                log.write(f"\n[返回码] {result.returncode}\n")
                if result.returncode != 0:
                    print(f"命令失败: {cmd} (返回码: {result.returncode})")
                    sys.exit(result.returncode)
        print(f"日志已保存到: {log_file}")
    else:
        # 只打印命令
        for cmd in commands:
            print(cmd)


if __name__ == '__main__':
    main()