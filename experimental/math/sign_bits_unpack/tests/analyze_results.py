#!/usr/bin/env python3
"""
性能测试结果分析工具
用于分析AscendC vs TBE性能对比结果的真实性
"""

import json
import os
import sys
import argparse
from typing import Dict, List, Any


def load_report(report_path: str) -> Dict[str, Any]:
    """加载性能测试报告"""
    with open(report_path, 'r') as f:
        return json.load(f)


def validate_results(report: Dict[str, Any]) -> List[str]:
    """
    验证测试结果的真实性
    返回问题列表，如果为空表示结果可信
    """
    issues = []
    
    # 检查基本结构
    if 'ascendc_results' not in report or 'tbe_results' not in report:
        issues.append("报告缺少必要的数据字段")
        return issues
    
    ascendc_results = report['ascendc_results']
    tbe_results = report['tbe_results']
    
    if not ascendc_results or not tbe_results:
        issues.append("测试结果为空")
        return issues
    
    # 1. 检查时间合理性
    for result in ascendc_results + tbe_results:
        elapsed_ms = result.get('elapsed_ms', 0)
        
        # 如果执行时间小于0.001ms，可能是假数据
        if elapsed_ms < 0.001:
            issues.append(f"输入大小 {result['input_size']}: 执行时间 {elapsed_ms}ms 过小，可能未真正执行算子")
        
        # 如果执行时间过长（超过1000ms对于小数据），可能有问题
        if result['input_size'] < 10000 and elapsed_ms > 1000:
            issues.append(f"输入大小 {result['input_size']}: 执行时间 {elapsed_ms}ms 异常过长")
    
    # 2. 检查吞吐量合理性
    for result in ascendc_results + tbe_results:
        throughput = result.get('throughput_gb_s', 0)
        
        # NPU内存带宽通常在100-1000 GB/s范围
        if throughput > 2000:
            issues.append(f"输入大小 {result['input_size']}: 吞吐量 {throughput:.2f} GB/s 超过合理范围")
        
        # 如果吞吐量过低（小于0.1 GB/s），可能有问题
        if throughput < 0.1 and result['input_size'] > 1000:
            issues.append(f"输入大小 {result['input_size']}: 吞吐量 {throughput:.2f} GB/s 过低")
    
    # 3. 检查两个版本的结果差异
    if len(ascendc_results) == len(tbe_results):
        for i, (a_result, t_result) in enumerate(zip(ascendc_results, tbe_results)):
            a_time = a_result['elapsed_ms']
            t_time = t_result['elapsed_ms']
            
            # 如果两个版本的时间完全相同，可能是假数据
            if abs(a_time - t_time) < 0.0001:
                issues.append(f"输入大小 {a_result['input_size']}: 两个版本执行时间完全相同，可能使用了相同的实现")
            
            # 如果差异过大（超过10倍），需要检查
            ratio = max(a_time, t_time) / min(a_time, t_time) if min(a_time, t_time) > 0 else 0
            if ratio > 10:
                issues.append(f"输入大小 {a_result['input_size']}: 两个版本性能差异过大 ({ratio:.1f}x)")
    
    # 4. 检查性能趋势
    # 通常随着数据量增大，吞吐量应该趋于稳定或略有提升
    ascendc_throughputs = [r['throughput_gb_s'] for r in ascendc_results]
    tbe_throughputs = [r['throughput_gb_s'] for r in tbe_results]
    
    if len(ascendc_throughputs) >= 3:
        # 检查是否所有吞吐量都相同（假数据的特征）
        if len(set(f"{t:.4f}" for t in ascendc_throughputs)) == 1:
            issues.append("AscendC所有测试用例吞吐量完全相同，可能是模拟数据")
        if len(set(f"{t:.4f}" for t in tbe_throughputs)) == 1:
            issues.append("TBE所有测试用例吞吐量完全相同，可能是模拟数据")
    
    return issues


def analyze_performance_trends(report: Dict[str, Any]) -> Dict[str, Any]:
    """分析性能趋势"""
    analysis = {
        'ascendc_trend': 'stable',
        'tbe_trend': 'stable',
        'scalability': 'good'
    }
    
    ascendc_results = report.get('ascendc_results', [])
    tbe_results = report.get('tbe_results', [])
    
    if len(ascendc_results) >= 3:
        # 分析AscendC趋势
        throughputs = [r['throughput_gb_s'] for r in ascendc_results]
        first_half = sum(throughputs[:len(throughputs)//2]) / (len(throughputs)//2)
        second_half = sum(throughputs[len(throughputs)//2:]) / (len(throughputs) - len(throughputs)//2)
        
        if second_half > first_half * 1.2:
            analysis['ascendc_trend'] = 'improving'
        elif second_half < first_half * 0.8:
            analysis['ascendc_trend'] = 'degrading'
    
    if len(tbe_results) >= 3:
        # 分析TBE趋势
        throughputs = [r['throughput_gb_s'] for r in tbe_results]
        first_half = sum(throughputs[:len(throughputs)//2]) / (len(throughputs)//2)
        second_half = sum(throughputs[len(throughputs)//2:]) / (len(throughputs) - len(throughputs)//2)
        
        if second_half > first_half * 1.2:
            analysis['tbe_trend'] = 'improving'
        elif second_half < first_half * 0.8:
            analysis['tbe_trend'] = 'degrading'
    
    return analysis


def print_report(report: Dict[str, Any], issues: List[str], analysis: Dict[str, Any]):
    """打印分析报告"""
    print("=" * 80)
    print("性能测试结果分析报告")
    print("=" * 80)
    print(f"\n测试时间: {report.get('test_time', 'N/A')}")
    print(f"测试配置: {report.get('test_config', {})}")
    
    # 打印原始结果
    print("\n" + "-" * 80)
    print("原始测试结果")
    print("-" * 80)
    print(f"{'输入大小':>12} {'AscendC(ms)':>15} {'TBE(ms)':>15} {'AscendC(GB/s)':>15} {'TBE(GB/s)':>15}")
    print("-" * 80)
    
    ascendc_results = report.get('ascendc_results', [])
    tbe_results = report.get('tbe_results', [])
    
    for i in range(max(len(ascendc_results), len(tbe_results))):
        a_result = ascendc_results[i] if i < len(ascendc_results) else {}
        t_result = tbe_results[i] if i < len(tbe_results) else {}
        
        size = a_result.get('input_size', t_result.get('input_size', 'N/A'))
        a_time = f"{a_result.get('elapsed_ms', 0):.4f}" if a_result else 'N/A'
        t_time = f"{t_result.get('elapsed_ms', 0):.4f}" if t_result else 'N/A'
        a_tp = f"{a_result.get('throughput_gb_s', 0):.4f}" if a_result else 'N/A'
        t_tp = f"{t_result.get('throughput_gb_s', 0):.4f}" if t_result else 'N/A'
        
        print(f"{size:>12} {a_time:>15} {t_time:>15} {a_tp:>15} {t_tp:>15}")
    
    # 打印对比结果
    print("\n" + "-" * 80)
    print("性能对比")
    print("-" * 80)
    print(f"{'输入大小':>12} {'AscendC(GB/s)':>15} {'TBE(GB/s)':>15} {'提升比例':>15} {'状态':>10}")
    print("-" * 80)
    
    comparison = report.get('comparison', [])
    for item in comparison:
        size = item['input_size']
        a_tp = item['ascendc_throughput_gb_s']
        t_tp = item['tbe_throughput_gb_s']
        improvement = item['improvement_percent']
        
        # 判断状态
        if improvement > 5:
            status = "✓ 优"
        elif improvement > -5:
            status = "≈ 平"
        else:
            status = "✗ 差"
        
        print(f"{size:>12} {a_tp:>15.4f} {t_tp:>15.4f} {improvement:>14.1f}% {status:>10}")
    
    # 打印摘要
    summary = report.get('summary', {})
    print("\n" + "-" * 80)
    print("性能摘要")
    print("-" * 80)
    print(f"AscendC平均吞吐: {summary.get('ascendc_avg_throughput', 0):.4f} GB/s")
    print(f"TBE平均吞吐: {summary.get('tbe_avg_throughput', 0):.4f} GB/s")
    print(f"平均性能提升: {summary.get('avg_improvement_percent', 0):.1f}%")
    print(f"AscendC趋势: {analysis['ascendc_trend']}")
    print(f"TBE趋势: {analysis['tbe_trend']}")
    
    # 打印验证结果
    print("\n" + "=" * 80)
    print("结果真实性验证")
    print("=" * 80)
    
    if not issues:
        print("✓ 所有检查通过，结果可信")
        print("\n验证项目:")
        print("  ✓ 执行时间在合理范围内")
        print("  ✓ 吞吐量在合理范围内")
        print("  ✓ 两个版本有合理差异")
        print("  ✓ 性能趋势正常")
    else:
        print(f"✗ 发现 {len(issues)} 个问题:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
        print("\n建议:")
        print("  1. 检查是否正确调用了真实算子（而非模拟）")
        print("  2. 确认算子已正确安装到OPP目录")
        print("  3. 检查测试环境是否为真实NPU设备")
        print("  4. 查看编译日志确认是否正确链接了算子库")
    
    print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(description='分析SignBitsUnpack性能测试结果')
    parser.add_argument('--report', type=str, 
                        default='benchmark_results/performance_report.json',
                        help='性能测试报告路径')
    parser.add_argument('--output', type=str,
                        help='输出分析结果到文件')
    
    args = parser.parse_args()
    
    # 检查报告文件
    if not os.path.exists(args.report):
        print(f"错误: 找不到报告文件 {args.report}")
        print("请先运行 run_real_benchmark.sh 生成测试报告")
        sys.exit(1)
    
    # 加载报告
    report = load_report(args.report)
    
    # 验证结果
    issues = validate_results(report)
    
    # 分析趋势
    analysis = analyze_performance_trends(report)
    
    # 打印报告
    print_report(report, issues, analysis)
    
    # 保存分析结果
    if args.output:
        analysis_result = {
            'report_file': args.report,
            'validation_issues': issues,
            'is_valid': len(issues) == 0,
            'trend_analysis': analysis,
            'summary': report.get('summary', {})
        }
        
        with open(args.output, 'w') as f:
            json.dump(analysis_result, f, indent=2)
        
        print(f"\n分析结果已保存到: {args.output}")
    
    # 返回退出码
    sys.exit(0 if len(issues) == 0 else 1)


if __name__ == '__main__':
    main()
