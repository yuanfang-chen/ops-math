#!/usr/bin/env python3
"""
MyApplyAdamw ST批量测试执行脚本

功能：
1. 从CSV文件读取测试用例
2. 批量执行测试用例
3. 生成测试报告

用法：
    python aclnn_test.py --csv testcases.csv --level L0
    python aclnn_test.py --csv testcases.csv --case OP-MyApplyAdamw-L0-001
"""

import argparse
import csv
import os
import subprocess
import sys
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional


class TestCase:
    """测试用例类"""
    
    def __init__(self, row: Dict[str, str]):
        self.case_id = row.get('case_id', '')
        self.case_name = row.get('case_name', '')
        self.test_purpose = row.get('test_purpose', '')
        self.test_category = row.get('test_category', '')
        
        # 输入张量
        self.var_shape = self._parse_shape(row.get('input_tensor_var_shape', '[]'))
        self.var_dtype = row.get('input_tensor_var_dtype', 'float32')
        self.grad_shape = self._parse_shape(row.get('input_tensor_grad_shape', '[]'))
        self.exp_avg_shape = self._parse_shape(row.get('input_tensor_exp_avg_shape', '[]'))
        self.exp_avg_sq_shape = self._parse_shape(row.get('input_tensor_exp_avg_sq_shape', '[]'))
        
        # 属性参数
        self.learning_rate = float(row.get('attr_learning_rate_value', '0.001'))
        self.beta1 = float(row.get('attr_beta1_value', '0.9'))
        self.beta2 = float(row.get('attr_beta2_value', '0.999'))
        self.epsilon = float(row.get('attr_epsilon_value', '1e-8'))
        self.weight_decay = float(row.get('attr_weight_decay_value', '0.01'))
        self.step = int(row.get('attr_step_value', '100'))
        
        # 预期结果
        self.expected_result = row.get('expected_result', 'PASS')
        self.precision_thd = float(row.get('precision_thd', '1e-5'))
        self.design_basis = row.get('design_basis', '')
    
    def _parse_shape(self, shape_str: str) -> List[int]:
        """解析shape字符串 "[1024, 1024]" -> [1024, 1024]"""
        shape_str = shape_str.strip()
        if shape_str.startswith('[') and shape_str.endswith(']'):
            shape_str = shape_str[1:-1]
        
        if not shape_str:
            return []
        
        parts = shape_str.split(',')
        shape = []
        for part in parts:
            part = part.strip()
            if part:
                try:
                    shape.append(int(part))
                except ValueError:
                    pass
        
        return shape
    
    def get_level(self) -> str:
        """获取测试级别（L0/L1/L2）"""
        if 'L0' in self.case_id:
            return 'L0'
        elif 'L1' in self.case_id:
            return 'L1'
        elif 'L2' in self.case_id:
            return 'L2'
        return 'UNKNOWN'
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'case_id': self.case_id,
            'case_name': self.case_name,
            'test_purpose': self.test_purpose,
            'test_category': self.test_category,
            'var_shape': self.var_shape,
            'var_dtype': self.var_dtype,
            'learning_rate': self.learning_rate,
            'beta1': self.beta1,
            'beta2': self.beta2,
            'epsilon': self.epsilon,
            'weight_decay': self.weight_decay,
            'step': self.step,
            'expected_result': self.expected_result,
            'precision_thd': self.precision_thd,
            'design_basis': self.design_basis
        }


class TestExecutor:
    """测试执行器"""
    
    def __init__(self, executable_path: str, csv_path: str, timeout: int = 120):
        self.executable_path = executable_path
        self.csv_path = csv_path
        self.timeout = timeout
        self.results = []
    
    def load_testcases_from_csv(self, csv_path: str, level: Optional[str] = None) -> List[TestCase]:
        """从CSV文件加载测试用例"""
        testcases = []
        
        if not os.path.exists(csv_path):
            print(f"Error: CSV file not found: {csv_path}")
            return testcases
        
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                tc = TestCase(row)
                
                # 按级别过滤
                if level and tc.get_level() != level:
                    continue
                
                testcases.append(tc)
        
        print(f"Loaded {len(testcases)} test cases from {csv_path}")
        return testcases
    
    def run_single_test(self, testcase: TestCase) -> Dict[str, Any]:
        """运行单个测试用例"""
        result = {
            'case_id': testcase.case_id,
            'case_name': testcase.case_name,
            'status': 'UNKNOWN',
            'message': '',
            'start_time': datetime.now().isoformat(),
            'end_time': '',
            'duration_ms': 0
        }
        
        start_time = datetime.now()
        
        try:
            # 调用C++测试程序
            # C++程序支持 --csv <path> --case <case_id> 参数
            
            print(f"Running test case: {testcase.case_id} - {testcase.case_name}")
            print(f"  Shape: {testcase.var_shape}, Dtype: {testcase.var_dtype}")
            print(f"  Hyperparams: lr={testcase.learning_rate}, beta1={testcase.beta1}, "
                  f"beta2={testcase.beta2}, step={testcase.step}")
            
            # 调用可执行文件，传入CSV文件路径和用例ID
            cmd = [
                self.executable_path,
                '--csv', self.csv_path,
                '--case', testcase.case_id
            ]
            
            # 继承当前环境变量，确保 LD_LIBRARY_PATH 正确传递
            env = os.environ.copy()
            
            process = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                timeout=self.timeout,
                env=env
            )
            
            # 解析输出
            if process.returncode == 0:
                result['status'] = 'PASS'
                result['message'] = 'Test passed on real NPU'
            else:
                result['status'] = 'FAIL'
                result['message'] = f'Test failed with return code {process.returncode}'
                if process.stdout:
                    result['message'] += f'\nSTDOUT: {process.stdout}'
                if process.stderr:
                    result['message'] += f'\nSTDERR: {process.stderr}'
            
            # 打印测试输出
            if process.stdout:
                print(process.stdout)
            
        except subprocess.TimeoutExpired:
            result['status'] = 'TIMEOUT'
            result['message'] = f'Test timeout after {self.timeout}s'
        except Exception as e:
            result['status'] = 'ERROR'
            result['message'] = str(e)
        finally:
            end_time = datetime.now()
            result['end_time'] = end_time.isoformat()
            result['duration_ms'] = int((end_time - start_time).total_seconds() * 1000)
        
        return result
    
    def run_all_tests(self, testcases: List[TestCase]) -> List[Dict[str, Any]]:
        """运行所有测试用例"""
        print(f"\n{'='*60}")
        print(f"Starting test execution: {len(testcases)} cases")
        print(f"{'='*60}\n")
        
        for i, tc in enumerate(testcases, 1):
            print(f"\n[{i}/{len(testcases)}] {tc.case_id}: {tc.case_name}")
            result = self.run_single_test(tc)
            self.results.append(result)
            
            status_symbol = '✓' if result['status'] == 'PASS' else '✗'
            print(f"  Result: {status_symbol} {result['status']} ({result['duration_ms']}ms)")
        
        return self.results
    
    def generate_report(self, output_path: str = 'test_report.json'):
        """生成测试报告"""
        total = len(self.results)
        passed = sum(1 for r in self.results if r['status'] == 'PASS')
        failed = sum(1 for r in self.results if r['status'] == 'FAIL')
        errors = sum(1 for r in self.results if r['status'] in ['ERROR', 'TIMEOUT'])
        
        report = {
            'summary': {
                'total': total,
                'passed': passed,
                'failed': failed,
                'errors': errors,
                'pass_rate': f"{passed/total*100:.2f}%" if total > 0 else "0%",
                'timestamp': datetime.now().isoformat()
            },
            'results': self.results
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n{'='*60}")
        print(f"Test Report Summary")
        print(f"{'='*60}")
        print(f"Total:   {total}")
        print(f"Passed:  {passed} ({report['summary']['pass_rate']})")
        print(f"Failed:  {failed}")
        print(f"Errors:  {errors}")
        print(f"{'='*60}")
        print(f"Report saved to: {output_path}")
        
        return report


def main():
    parser = argparse.ArgumentParser(description='MyApplyAdamw ST Batch Test Runner')
    parser.add_argument('--csv', required=True, help='Path to test case CSV file')
    parser.add_argument('--level', choices=['L0', 'L1', 'L2'], help='Test level to run')
    parser.add_argument('--case', help='Specific test case ID to run')
    parser.add_argument('--timeout', type=int, default=120, help='Timeout per test case in seconds')
    parser.add_argument('--executable', default='./aclnn/build/bin/test_aclnn_my_apply_adamw',
                        help='Path to test executable')
    parser.add_argument('--output', default='test_report.json', help='Output report path')
    
    args = parser.parse_args()
    
    # 创建执行器
    executor = TestExecutor(args.executable, args.csv, args.timeout)
    
    # 加载测试用例
    testcases = executor.load_testcases_from_csv(args.csv, args.level)
    
    if not testcases:
        print("No test cases found!")
        return 1
    
    # 过滤特定用例
    if args.case:
        testcases = [tc for tc in testcases if tc.case_id == args.case]
        if not testcases:
            print(f"Test case not found: {args.case}")
            return 1
    
    # 执行测试
    executor.run_all_tests(testcases)
    
    # 生成报告
    report = executor.generate_report(args.output)
    
    # 返回码
    return 0 if report['summary']['failed'] == 0 and report['summary']['errors'] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
