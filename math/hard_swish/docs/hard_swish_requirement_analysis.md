# HardSwish 需求文档

## 基本信息
- **算子名称**：HardSwish
- **数学公式**：`y = x * ReLU6(x + 3) / 6`
  - 等价于：`y = x * min(max(x + 3, 0), 6) / 6`
  - 分段函数表示：
    - 当 x ≤ -3 时，y = 0
    - 当 -3 < x < 3 时，y = x * (x + 3) / 6
    - 当 x ≥ 3 时，y = x
- **仓规划**：ops-math/math/HardSwish
- **算子类型**：激活函数（Activation）

## 输入输出规格
### 输入
- **x**：任意维度 tensor (0D~8D)
  - shape: 任意shape
  - dtype: float16 / float32 / bfloat16

### 输出
- **y**：与输入 x 同shape、同dtype
  - shape: 与 x 相同
  - dtype: 与 x 相同

## 数据类型支持
- [x] float16 (fp16)
- [x] float32 (fp32)
- [x] bfloat16 (bf16)

## 精度要求
- **float16**: 双千分之一（相对误差 ≤ 0.001）
- **float32**: 双万分之一（相对误差 ≤ 0.0001）
- **bfloat16**: 双千分之一（相对误差 ≤ 0.001）

## 目标环境
- **服务器类型**：Ascend910B (A2服务器)
- **AI Core 数量**：24核
- **CANN 版本**：8.5.0

## 约束条件
- **输入shape约束**：
  - 支持0维（标量）到8维tensor
  - 总元素个数无限制（受限于设备内存）
- **对齐要求**：
  - 数据内存地址需32字节对齐（由框架保证）
- **特殊场景**：
  - 空tensor（元素个数为0）需要正确处理
  - 大shape需要支持多核并行

## 性能预期
- **性能目标**：优先保证精度正确性，性能优化在Phase 3进行
- **性能基线**：参考 PyTorch 实现的性能数据
- **优化方向**：双缓冲、流水线并行、向量化计算

## 参考实现
- **PyTorch**: `torch.nn.functional.hardswish(x)`
- **ONNX**: `HardSigmoid` + `Mul` 组合
- **TensorFlow**: `tf.nn.hard_swish(x)`

## 开发优先级
1. **Phase 1**：实现基础功能，支持 float16，固定shape测试
2. **Phase 2**：扩展数据类型支持（float32、bfloat16），完善边界处理
3. **Phase 3**：性能优化（双缓冲、流水线）

## 风险评估
- **低风险**：标准激活函数，实现相对简单
- **注意事项**：
  - bfloat16 在 Ascend910B 上的支持需要确认 API 可用性
  - 需要正确处理数值边界（x = -3, x = 3）

## 验收标准
1. **功能验收**：支持所有声明的数据类型和shape
2. **精度验收**：NPU 结果与 CPU golden 数据比对通过
3. **性能验收**：无性能回归（可选，Phase 3）

---
**文档创建时间**：2026-02-26 23:02
**文档状态**：待用户确认
