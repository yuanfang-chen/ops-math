# DeepNorm 算子需求分析

## 1. 算子概述

### 1.1 算子名称
- **中文名称**: DeepNorm
- **英文名称**: DeepNorm
- **算子类型**: conversion
- **目标芯片**: ascend910B (arch32)

### 1.2 算子功能
DeepNorm 是一种深度归一化算子，结合了残差连接和归一化操作。该算子首先对输入 x 和残差 gx 进行加权融合，然后在指定的归约维度上进行归一化，最后应用缩放和平移参数。

**核心特性**：
- 支持残差连接：x' = alpha * x + gx
- 动态归约维度：由 beta/gamma 的形状决定
- 多输出：同时输出归一化结果、均值和逆标准差
- 仅支持 ascend910B 芯片（arch32 架构）

## 2. 数学公式

### 2.1 计算步骤

```
步骤1: 计算融合输入
    x'_i = alpha * x_i + gx_i

步骤2: 计算均值（在归约维度上）
    mean = (1/n) * sum(x'_i)

步骤3: 计算方差和逆标准差
    var = (1/n) * sum((x'_i - mean)^2)
    rstd = sqrt(var( + epsilon)

步骤4: 计算归一化输出
    y = ((x' - mean) / rstd) * gamma + beta
```

### 2.2 参数说明

| 参数名 | 类型 | 说明 | 默认值 |
|--------|------|------|--------|
| x | Tensor | 输入张量 | - |
| gx | Tensor | 残差张量（与 x 同 shape） | - |
| gamma | Tensor | 缩放参数（形状对应归约维度） | - |
| beta | Tensor | 平移参数（与 gamma 同 shape） | - |
| alpha | Float | 融合系数 | 0.3f |
| epsilon | Float | 数值稳定性参数 | 1e-6 |

## 3. 输入输出规格

### 3.1 输入张量

| 输入名 | 数据类型 | 数据格式 | 形状约束 |
|--------|---------|---------|---------|
| x | FLOAT, BFLOAT16, FLOAT16 | ND | 任意维度 |
| gx | FLOAT, BFLOAT16, FLOAT16 | ND | 与 x 同 shape |
| gamma | FLOAT, BFLOAT16, FLOAT16 | ND | 维度数与 x 相同 |
| beta | FLOAT, BFLOAT16, FLOAT16 | ND | 与 gamma 同 shape |

### 3.2 输出张量

| 输出名 | 数据类型 | 数据格式 | 形状规则 |
|--------|---------|---------|---------|
| mean | FLOAT, BFLOAT16, FLOAT16 | ND | 与 x 同 rank，归约维度置为1 |
| rstd | FLOAT, BFLOAT16, FLOAT16 | ND | 与 mean 同 shape |
| y | FLOAT, BFLOAT16, FLOAT16 | ND | 与 x 同 shape |

### 3.3 归约维度规则

**规则**：
- 归约维度由 beta/gamma 的形状决定
- beta/gamma 的维度就是归约维度
- 例如：x=[N,C,H,W], beta=[H,W] → 归约维度为 H,W，不归约维度为 N,C

**示例**：

| 输入 x | beta/gamma | 归约维度 | 不归约维度 | mean/rstd 输出 | y 输出 |
|--------|------------|----------|------------|----------------|--------|
| [N,C,H,W] | [H,W] | H,W | N,C | [N,C,1,1] | [N,C,H,W] |
| [B,C,H,W] | [C,H,W] | C,H,W | B | [B,1,1,1] | [B,C,H,W] |
| [N,D] | [D] | D | N | [N,1] | [N,D] |

## 4. 约束条件

### 4.1 输入约束
- x 和 gx 的 shape 必须完全相同
- gamma 和 beta 的 shape 必须完全相同
- gamma/beta 的 rank 必须与 x 的 rank 相同
- 所有输入的数据类型必须相同

### 4.2 输出约束
- mean 和 rstd 的 shape 必须相同
- y 的 shape 必须与 x 的 shape 相同
- 所有输出的数据类型必须与输入的数据类型相同

### 4.3 数值约束
- alpha 的值范围：[0, 1]
- epsilon 的值范围：(0, +∞)

## 5. 数据类型和格式支持

### 5.1 支持的数据类型
- FLOAT (float32)
- BFLOAT16 (bfloat16)
- FLOAT16 (float16)

### 5.2 支持的数据格式
- ND (任意维度）

### 5.3 芯片支持
- Ascend910B (Atlas A2 训练/推理)

## 6. 参考实现

### 6.1 代码风格参考
- 算子：ops-math/conversion/im2col
- 架构：arch32（而非 arch35）

### 6.2 目录结构要求
- 不需要 op_host/op_api 目录
- op_kernel 实现去除 _apt 后缀（deepnorm.cpp 而非 deepnorm_apt.cpp）

### 6.3 配置要求
- COMPUTE_UNIT: ascend910B
- TILING_DIR: arch32
- 配置目录：op_host/config/ascend910b/

## 7. 开发要求

### 7.1 开发阶段
1. 设计阶段（已完成）
2. 开发阶段
3. 验证阶段
4. 测试阶段

### 7.2 质量要求
- 代码风格符合 ops-math 规范
- 支持所有指定的数据类型
- 支持动态形状和动态 rank
- 通过所有单元测试和集成测试
- 精度满足要求

### 7.3 性能要求
- 多核并行优化
- 流水线优化（双缓冲）
- 内存访问优化

## 8. 交付物清单

### 8.1 代码文件
- [ ] CMakeLists.txt
- [ ] op_host/deepnorm_def.cpp
- [ ] op_host/deepnorm_infershape.cpp
- [ ] op_host/arch32/deepnorm_tiling_arch32.cpp
- [ ] op_host/arch32/deepnorm_tiling_arch32.h
- [ ] op_kernel/deepnorm.cpp
- [ ] op_kernel/arch32/deepnorm_tilingdata.h
- [ ] op_kernel/arch32/deepnorm_tilingkey.h
- [ ] op_kernel/arch32/deepnorm_kernel.h
- [ ] op_graph/deepnorm_proto.h
- [ ] op_api/aclnn_deepnorm.h
- [ ] op_api/aclnn_deepnorm.cpp
- [ ] op_api/deepnorm.h
- [ ] op_api/deepnorm.cpp

### 8.2 配置文件
- [ ] op_host/config/ascend910b/deepnorm_binary.json
- [ ] op_host/config/ascend910b/deepnorm_simplified_key.ini

### 8.3 文档文件
- [ ] README.md
- [ ] docs/aclnnDeepnorm.md

### 8.4 示例文件
- [ ] examples/test_aclnn_deepnorm.cpp
- [ ] examples/test_geir_deepnorm.cpp

### 8.5 测试文件
- [ ] tests/ut/op_api/test_aclnn_deepnorm.cpp
- [ ] tests/ut/op_host/test_deepnorm_infershape.cpp
- [ ] tests/ut/op_host/arch32/test_deepnorm_tiling.cpp
- [ ] tests/st/aclnnDeepnorm/executor_aclnnDeepnorm.py
- [ ] tests/st/aclnnDeepnorm/all_aclnnDeepnorm.json

## 9. 验收标准

### 9.1 编译通过
- 所有目标芯片编译通过
- 无编译警告

### 9.2 测试通过
- 所有单元测试通过
- 所有集成测试通过
- 精度测试通过

### 9.3 文档完整
- 所有文档齐全
- 文档内容准确

### 9.4 代码规范
- 代码风格符合规范
- 代码注释充分
- 无安全漏洞
