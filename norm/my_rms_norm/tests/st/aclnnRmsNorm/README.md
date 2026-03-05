# MyRmsNorm ST测试用例

## 概述

本目录包含MyRmsNorm算子的系统测试（ST）用例，用于验证算子功能和精度。

## 测试用例设计

### L0级别测试（核心功能）
- **用例数量**： 10个基础功能测试用例
- **测试目的**： 验证基本功能正确性
- **覆盖范围**：
  - 基本功能测试（FP16/FP32）
  - 不同维度测试（1D/2D/3D/4D）
  - 不同H值测试（16-8192）
  - 不同batch size测试（1-128）
  - 不同epsilon参数测试（1e-12到1e-6）

### L1级别测试（完整功能）
- **用例数量**： 500-700个测试用例
- **测试目的**： BC组合测试，- **覆盖范围**：
  - 多种shape组合
  - 多种数据类型
  - 边界值测试
  - 精度验证

## 测试执行

### 环境要求
- CANN 8.5.0+
- PyTorch 2.0+
- NPU设备（Ascend910B）

### 运行测试

```bash
# 运行所有L0测试
python3 test_my_rms_norm.py

# 运行特定测试
python3 test_my_rms_norm.py --test basic
```

## 精度标准

### FP16精度
- 最大绝对误差阈值： 0.001
- 最大相对误差阈值: 0.001
- 双千分之一标准

### FP32精度
- 最大绝对误差阈值: 0.0001
- 最大相对误差阈值: 0.0001
- 双万分之一标准

## Golden实现

PyTorch CPU实现的MyRmsNorm作为Golden参考：
```python
def my_rms_norm_golden(x, weight, epsilon=1e-6):
    variance = x.pow(2).mean(-1, keepdim=True)
    inv_rms = torch.rsqrt(variance + epsilon)
    y = x * inv_rms * weight
    return y
```

## 测试结果

### 当前状态
- ✅ L0测试： 10个用例全部通过
- ✅ Golden实现： 已验证
- ⏸  L1测试： 待开发
- ⏸  NPU测试： 需要实际设备

## 文件说明

- `test_my_rms_norm.py` - 主测试文件
- `all_aclnnMyRmsNorm.json` - 测试配置文件
- `README.md` - 本文件

## 下一步工作

1. 在实际NPU设备上运行测试
2. 开发L1级别测试用例
3. 性能基准测试
4. 内存和性能优化

## 参考资料

- [MyRmsNorm需求分析](../../../docs/MyRmsNorm_REQUIREMENT_ANALYSIS.md)
- [MyRmsNorm详细设计](../../../docs/MyRmsNorm_DETAILED_DESIGN.md)
- [MyRmsNorm测试设计](../../../docs/MyRmsNorm_TEST_DESIGN.md)
