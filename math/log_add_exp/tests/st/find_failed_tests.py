#!/usr/bin/env python3
import re

with open('st_final_accuracy_test.log', 'r') as f:
    content = f.read()

# 分割成测试用例块
test_blocks = re.split(r'--- Test: (\S+) ---', content)[1:]  # 跳过第一个空块

failed_tests = []
for i in range(0, len(test_blocks), 2):
    test_name = test_blocks[i]
    test_content = test_blocks[i+1] if i+1 < len(test_blocks) else ""
    
    # 查找失败标记
    fail_match = re.search(r'\[FAIL\] (\d+) mismatches out of (\d+) elements \(pass_rate=([\d.]+)%', test_content)
    if fail_match:
        mismatch_count = int(fail_match.group(1))
        total_elements = int(fail_match.group(2))
        pass_rate = float(fail_match.group(3))
        
        # 提取误差信息
        mismatch_lines = re.findall(r'Mismatch \[(\d+)\]: expected=([\d.e+-]+), actual=([\d.e+-]+), rel_err=([\d.e+-]+)', test_content)
        
        failed_tests.append({
            'name': test_name,
            'mismatch_count': mismatch_count,
            'total_elements': total_elements,
            'pass_rate': pass_rate,
            'mismatches': mismatch_lines[:5]  # 只保留前5个
        })

print("失败用例详情:\n")
for test in failed_tests:
    print(f"用例名: {test['name']}")
    print(f"  失败元素: {test['mismatch_count']}/{test['total_elements']}")
    print(f"  通过率:   {test['pass_rate']}%")
    print(f"  失败率:   {(test['mismatch_count']/test['total_elements']*100):.4f}%")
    
    if test['mismatches']:
        print(f"  误差样例（前5个）:")
        for idx, expected, actual, rel_err in test['mismatches']:
            print(f"    [索引{idx}] expected={expected}, actual={actual}, rel_err={rel_err}")
    print()

