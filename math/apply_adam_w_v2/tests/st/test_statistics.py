#!/usr/bin/env python3
"""
ApplyAdamWV2 测试统计生成器
"""
import csv
from collections import defaultdict

# 读取测试用例 CSV
csv_file = "apply_adam_w_v2_l0_testcases.csv"

with open(csv_file, 'r') as f:
    reader = csv.DictReader(f)
    testcases = list(reader)

print("="*80)
print("ApplyAdamWV2 测试统计报告")
print("="*80)
print()

# 统计数据类型分布
dtype_count = defaultdict(int)
for tc in testcases:
    dtype_count[tc['dtype']] += 1

print("📊 数据类型分布:")
print("-" * 40)
for dtype, count in sorted(dtype_count.items()):
    bar = "█" * (count // 2)
    print(f"  {dtype:<12} {bar} {count}")
print()

# 统计形状维度分布
dim_count = defaultdict(int)
for tc in testcases:
    shape_str = tc['shape']
    dim = shape_str.count(',') + 1
    dim_count[f"{dim}D"] += 1

print("📐 形状维度分布:")
print("-" * 40)
for dim, count in sorted(dim_count.items()):
    bar = "█" * count
    print(f"  {dim:<4} {bar} {count}")
print()

# 统计参数值分布
print("⚙️  参数值分布:")
print("-" * 40)

# lr 分布
lr_values = [tc['lr'] for tc in testcases]
unique_lr = sorted(set(lr_values))
print(f"  学习率 (lr): {len(unique_lr)} 种")
for lr in unique_lr:
    count = lr_values.count(lr)
    print(f"    - {lr}: {count} 个用例")

# beta1 分布
beta1_values = [tc['beta1'] for tc in testcases]
unique_beta1 = sorted(set(beta1_values))
print(f"  beta1: {len(unique_beta1)} 种")
for beta1 in unique_beta1:
    count = beta1_values.count(beta1)
    print(f"    - {beta1}: {count} 个用例")

# beta2 分布
beta2_values = [tc['beta2'] for tc in testcases]
unique_beta2 = sorted(set(beta2_values))
print(f"  beta2: {len(unique_beta2)} 种")
for beta2 in unique_beta2:
    count = beta2_values.count(beta2)
    print(f"    - {beta2}: {count} 个用例")

print()

# 总体统计
print("📈 总体统计:")
print("-" * 40)
print(f"  总测试用例数: {len(testcases)}")
print(f"  数据类型覆盖: {len(dtype_count)} 种")
print(f"  形状维度覆盖: {len(dim_count)} 种")
print(f"  参数组合数: {len(unique_lr) * len(unique_beta1) * len(unique_beta2)}")
print()

print("="*80)
print("✅ 测试覆盖范围分析完成")
print("="*80)
