#!/usr/bin/env python3
import re

# 读取测试日志
with open('st_final_accuracy_test.log', 'r') as f:
    content = f.read()

# 提取所有测试用例
test_pattern = r'--- Test: (\S+) ---'
tests = re.findall(test_pattern, content)

# 提取失败用例
fail_pattern = r'--- Test: (\S+) ---.*?\[FAIL\] (\d+) mismatches out of (\d+) elements \(pass_rate=([\d.]+)%'
fail_matches = re.findall(fail_pattern, content, re.DOTALL)

# 统计
total = len(tests)
failed = len(fail_matches)
passed = total - failed

# 按 dtype 分类
fp32_tests = [t for t in tests if t.startswith('FP32_')]
fp16_tests = [t for t in tests if t.startswith('FP16_')]
bf16_tests = [t for t in tests if t.startswith('BF16_')]

fp32_failed = [f for f in fail_matches if f[0].startswith('FP32_')]
fp16_failed = [f for f in fail_matches if f[0].startswith('FP16_')]
bf16_failed = [f for f in fail_matches if f[0].startswith('BF16_')]

print("=" * 60)
print("LogAddExp 最终精度验收测试结果")
print("=" * 60)
print(f"\n总体统计:")
print(f"  总用例数: {total}")
print(f"  通过数:   {passed}")
print(f"  失败数:   {failed}")
print(f"  通过率:   {passed/total*100:.2f}%")

print(f"\n按数据类型统计:")
print(f"  FP32: {len(fp32_tests)} 用例, 失败 {len(fp32_failed)} 个")
print(f"  FP16: {len(fp16_tests)} 用例, 失败 {len(fp16_failed)} 个")
print(f"  BF16: {len(bf16_tests)} 用例, 失败 {len(bf16_failed)} 个")

print(f"\n失败用例详情:")
for test_name, mismatch_count, total_elements, pass_rate in fail_matches:
    print(f"\n  [{test_name}]")
    print(f"    失败元素: {mismatch_count}/{total_elements}")
    print(f"    通过率:   {pass_rate}%")
    
    # 判断失败类型
    mismatch_int = int(mismatch_count)
    total_int = int(total_elements)
    fail_rate = (mismatch_int / total_int) * 100
    
    if mismatch_int == 1:
        print(f"    类型:     单元素失败（边缘情况）")
    elif fail_rate < 2.0:
        print(f"    类型:     极小比例失败（{fail_rate:.2f}%）")
    else:
        print(f"    类型:     显著失败（{fail_rate:.2f}%）")

print("\n" + "=" * 60)
