# MyRmsNorm 算子需求分析文档

## 1. 基本信息

| 项目 | 内容 |
|------|------|
| **算子名称** | MyRmsNorm |
| **算子类型** | 归一化算子 |
| **算子仓路径** | ops-math_8504 |
| **子目录规划** | norm/MyRmsNorm（建议创建norm子类别） |
| **目标芯片** | ascend910（Atlas 训练系列产品） |
| **CANN版本** | 8.5.0 |
| **创建日期** | 2026-02-26 |

## 2. 数学公式

### 2.1 核心公式

**MyRmsNorm** (Root Mean Square Layer Normalization) 是LayerNorm的简化变体：

```
y = x * rsqrt(mean(x^2, axis=-1, keepdims=True) + epsilon) * weight
```

等价形式：
```
rms = sqrt(mean(x^2, axis=-1, keepdims=True) + epsilon)
y = x / rms * weight
```

### 2.2 参数说明

| 参数 | 类型 | 说明 |
|------|------|------|
| `x` | Tensor | 输入张量，shape为 [..., H]，其中H是归一化的维度 |
| `weight` | Tensor | 缩放权重，shape为 [H]，与归一化维度大小相同 |
| `epsilon` | float | 防止除零的小常数，默认值为 1e-6 或 1e-5 |
| `y` | Tensor | 输出张量，shape与输入x相同 |

### 2.3 与LayerNorm的区别

| 特性 | LayerNorm | MyRmsNorm |
|------|-----------|---------|
| **均值中心化** | 有（减去均值） | 无 |
| **方差计算** | E[(x-μ)²] | E[x²] |
| **计算复杂度** | 较高 | 较低 |
| **性能** | 较慢 | 更快 |
| **精度** | 标准归一化 | 近似归一化 |
| **应用场景** | 通用 | LLM（如LLaMA、Gopher） |

## 3. 输入输出规格

### 3.1 输入规格

| 输入 | Shape | DType | 约束 |
|------|-------|-------|------|
| `x` | [*, H] | FLOAT16, FLOAT, BFLOAT16 | 维度≤8，H>0 |
| `weight` | [H] | 与x相同 | 1维张量 |
| `epsilon` | scalar | FLOAT | 可选，默认1e-6 |

### 3.2 输出规格

| 输出 | Shape | DType | 说明 |
|------|-------|-------|------|
| `y` | [*, H] | 与x相同 | 归一化后的输出 |
| `rstd` (可选) | [*] | FLOAT32 | 用于反向传播的中间结果 |

### 3.3 中间变量

| 变量 | Shape | DType | 说明 |
|------|-------|-------|------|
| `x_squared` | [*, H] | 与x相同 | x * x |
| `mean_sq` | [*] 或 [*, 1] | FLOAT32 | mean(x²) |
| `rms` | [*] 或 [*, 1] | FLOAT32 | sqrt(mean_sq + epsilon) |
| `inv_rms` | [*] 或 [*, 1] | FLOAT32 | 1 / rms |

## 4. 支持的数据类型

### 4.1 推荐优先级

| 优先级 | 数据类型 | 说明 |
|--------|----------|------|
| P0 | FLOAT16 | 训练和推理的主要类型 |
| P1 | FLOAT | 高精度场景 |
| P2 | BFLOAT16 | A2/A3系列产品支持 |

### 4.2 各芯片支持情况

| 数据类型 | ascend910 | ascend910B | 说明 |
|----------|-----------|------------|------|
| FLOAT16 | ✅ | ✅ | 必须支持 |
| FLOAT | ✅ | ✅ | 必须支持 |
| BFLOAT16 | ❌ | ✅ | 仅A2+支持 |

## 5. 功能规格

### 5.1 基础功能（Phase 1）

- [x] 支持FLOAT16输入输出
- [x] 支持FLOAT输入输出
- [x] 支持自定义epsilon参数
- [x] 支持任意维度输入（≤8维）
- [x] 支持非连续Tensor

### 5.2 扩展功能（Phase 2）

- [ ] 支持BFLOAT16（仅A2+芯片）
- [ ] 支持反向传播（MyRmsNormGrad）
- [ ] 支持多层并行计算
- [ ] 支持动态shape

### 5.3 性能优化（Phase 3）

- [ ] 双缓冲优化
- [ ] 多核并行
- [ ] 流水线优化
- [ ] 内存复用优化

## 6. 精度要求

### 6.1 精度标准

| 数据类型 | 相对误差阈值 | 绝对误差阈值 |
|----------|--------------|--------------|
| FLOAT | 1e-5 | 1e-6 |
| FLOAT16 | 1e-3 | 1e-4 |
| BFLOAT16 | 1e-2 | 1e-3 |

### 6.2 测试场景

1. **数值范围测试**
   - 正常范围：[-10, 10]
   - 边界范围：[-100, 100]
   - 极小值测试：epsilon附近

2. **Shape覆盖测试**
   - 单层：[H]
   - 两层：[B, H]
   - 三层：[B, S, H]（LLM典型场景）
   - 多层：[B, S, N, H]（多头注意力）

3. **特殊场景测试**
   - 非连续Tensor
   - 大shape（H > 4096）
   - 小shape（H < 64）

## 7. 仓规划建议

### 7.1 子目录结构

```
ops-math_8504/
└── norm/                          # 新建norm子类别
    └── MyRmsNorm/
        ├── CMakeLists.txt
        ├── README.md
        ├── docs/
        │   ├── MyRmsNorm_REQUIREMENT_ANALYSIS.md
        │   ├── MyRmsNorm_DETAILED_DESIGN.md
        │   └── MyRmsNorm_TEST_DESIGN.md
        ├── examples/
        │   └── test_aclnn_my_rms_norm.cpp
        ├── op_api/
        │   ├── aclnn_my_rms_norm.h
        │   └── aclnn_my_rms_norm.cpp
        ├── op_graph/
        │   └── my_rms_norm_proto.h
        ├── op_host/
        │   ├── my_rms_norm_tiling.h
        │   ├── my_rms_norm_tiling.cpp
        │   ├── my_rms_norm_infershape.cpp
        │   └── my_rms_norm_def.cpp
        ├── op_kernel/
        │   ├── my_rms_norm.h
        │   └── my_rms_norm.cpp
        └── tests/
            ├── ut/
            │   └── op_host/
            └── st/
                └── test_my_rms_norm.py
```

### 7.2 算子仓依赖

**依赖的现有算子**（可用于组合实现）：
- `math/reduce_mean`: 计算均值
- `math/rsqrt`: 计算平方根倒数
- `math/square`: 计算平方（可使用Mul代替）
- `math/mul`: 乘法运算

**优化策略**：
- 建议实现为**单一融合算子**，而非调用多个小算子
- 减少内存读写，提高性能
- 利用NPU的向量计算能力

## 8. 技术可行性评估

### 8.1 可行性分析

| 评估项 | 结论 | 说明 |
|--------|------|------|
| **API支持** | ✅ 可行 | Ascend C提供完整的向量计算API |
| **性能预期** | ✅ 良好 | 单一融合算子，访存效率高 |
| **精度预期** | ✅ 达标 | FP16/FP32精度满足要求 |
| **开发难度** | 中等 | 需要处理Tiling和精度转换 |

### 8.2 关键技术点

1. **Tiling策略**
   - 按H维度切分（归一化维度）
   - 考虑UB空间限制
   - 支持大shape场景

2. **精度转换**
   - 计算mean时提升到FP32
   - 输出转回原数据类型
   - 使用Cast API进行转换

3. **内存管理**
   - 合理规划UB空间
   - 减少临时变量
   - 支持workspace机制

### 8.3 风险点

| 风险 | 级别 | 缓解措施 |
|------|------|----------|
| 精度溢出（FP16） | 中 | 中间计算使用FP32 |
| 大shape性能 | 低 | 优化Tiling策略 |
| 反向传播实现 | 低 | Phase 2再考虑 |

## 9. 参考实现

### 9.1 PyTorch参考

```python
import torch

def my_rms_norm(x, weight, epsilon=1e-6):
    """
    Args:
        x: [*, H] 输入张量
        weight: [H] 缩放权重
        epsilon: 防止除零
    Returns:
        y: [*, H] 输出张量
    """
    # 计算均方值
    variance = x.pow(2).mean(-1, keepdim=True)
    # 计算RMS的倒数
    inv_rms = torch.rsqrt(variance + epsilon)
    # 归一化并缩放
    y = x * inv_rms * weight
    return y
```

### 9.2 Ascend C实现思路

```cpp
// 伪代码示意
template<typename T>
__aicore__ void MyRmsNormKernel(GM_ADDR x, GM_ADDR weight, GM_ADDR y, 
                                GM_ADDR workspace, GM_ADDR tiling) {
    // 1. 加载Tiling参数
    // 2. 分块加载数据到UB
    // 3. 计算 x^2
    // 4. 计算沿H维度的reduce_mean（需要FP32累加）
    // 5. 计算 rsqrt(mean + epsilon)
    // 6. 计算 y = x * inv_rms * weight
    // 7. 存储结果
}
```

## 10. 验收标准

### 10.1 功能验收

- [ ] 所有ST测试用例通过（精度阈值内）
- [ ] 所有UT测试用例通过
- [ ] 支持所有声明的数据类型
- [ ] 支持所有声明的shape范围

### 10.2 性能验收（可选）

- [ ] 性能不低于参考实现
- [ ] 大shape场景无明显性能下降
- [ ] 内存占用合理

### 10.3 代码质量

- [ ] 通过代码检视
- [ ] 符合编码规范
- [ ] 文档完整

## 11. 开发计划

| 阶段 | 内容 | 预计时间 |
|------|------|----------|
| Phase 1 | 基础功能实现（FP16/FP32） | 主开发周期 |
| Phase 2 | 扩展功能（BF16、反向传播） | 后续迭代 |
| Phase 3 | 性能优化（双缓冲、多核） | 性能调优 |

## 12. 附录

### 12.1 相关算子

- **LayerNorm**: 标准层归一化
- **GroupNorm**: 分组归一化
- **InstanceNorm**: 实例归一化
- **BatchNorm**: 批归一化

### 12.2 应用场景

1. **LLM训练/推理**
   - LLaMA系列模型
   - Gopher模型
   - 其他现代Transformer模型

2. **推荐场景**
   - 替代LayerNorm提升性能
   - 对精度不敏感的场景

### 12.3 参考资料

- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
- ops-math_8504/math/reduce_mean（均值计算参考）
- ops-math_8504/math/rsqrt（平方根倒数参考）
- ops-math_8504/docs/zh/context/（开发文档）

---

**文档版本**: v1.0  
**最后更新**: 2026-02-26  
**审核状态**: 待审核
