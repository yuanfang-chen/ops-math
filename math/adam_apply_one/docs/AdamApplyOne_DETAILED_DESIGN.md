# AdamApplyOne 算子详细设计文档

## 1. 基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | AdamApplyOne |
| 算子仓 | ops-math |
| 子类别 | math |
| 设计日期 | 2026-02-28 |
| 目标芯片 | Ascend 910B |
| 参考实现 | ops-nn/optim/adam_apply_one |

## 2. 功能描述

AdamApplyOne 算子实现 Adam 优化算法的单步计算和更新，用于对模型中的一个参数（如权重）完成 Adam 优化器的核心计算。

## 3. 数学公式

```
output_0 = input_0^2 × mul_3_x + input_1 × mul_2_x

output_1 = input_2 × mul_0_x + input_0 × mul_1_x

output_2 = input_3 - (output_1 / sqrt(output_0) + add_2_y) × input_4
```

## 4. 架构设计（4+1 视图）

### 4.1 逻辑视图

算子的逻辑计算流程如下：

```
输入层：
  input0, input1, input2, input3, input4
  mul0_x, mul1_x, mul2_x, mul3_x, add2_y

计算层：
  Step 1: OpPower = input0^2
  Step 2: OpTmp1 = OpPower × mul3_x
  Step 3: OpTmp2 = input1 × mul2_x
  Step 4: output0 = OpTmp1 + OpTmp2

  Step 5: OpTmp3 = input2 × mul0_x
  Step 6: OpTmp4 = input0 × mul1_x
  Step 7: output1 = OpTmp3 + OpTmp4

  Step 8: OpSqrt = sqrt(output0)
  Step 9: OpTmpAdd = OpSqrt + add2_y
  Step 10: OpTmpDiv = output1 / OpTmpAdd
  Step 11: OpTmpMul = OpTmpDiv × input4
  Step 12: output2 = input3 - OpTmpMul

输出层：
  output0, output1, output2
```

### 4.2 部署视图

算子部署在 ops-math/math/adam_apply_one 目录下，包含以下模块：

```
ops-math/math/adam_apply_one/
├── op_host/              # Host 侧实现
│   ├── adam_apply_one_def.cpp           # 算子信息库
│   ├── adam_apply_one_infershape.cpp     # Infershape 实现
│   └── arch32/
│       ├── adam_apply_one_tiling_arch32.h    # Tiling 类定义
│       └── adam_apply_one_tiling_arch32.cpp  # Tiling 实现
├── op_kernel/            # Device 侧 Kernel 实现
│   ├── adam_apply_one.cpp               # Kernel 入口
│   └── arch32/
│       ├── adam_apply_one_dag.h        # DAG 计算图定义
│       └── adam_apply_one_tiling_key.h # TilingKey 定义
├── op_graph/             # 图模式适配
│   ├── adam_apply_one_proto.h          # 图模式原型
│   └── adam_apply_one_graph_infer.cpp   # InferDataType 实现
├── op_api/              # aclnn 接口（自动生成）
└── tests/               # 测试用例
    └── ut/
        ├── op_host/
        │   ├── test_adam_apply_one_infershape.cpp
        │   └── arch32/
        │       └── test_adam_apply_one_tiling.cpp
        └── op_api/
            └── test_aclnn_adam_apply_one.cpp
```

### 14.2 编译配置

**soc_version**：ascend910b

**impl_mode**：high_performance

**auto_sync**：true

### 14.3 测试用例

**测试场景**：
- 静态 shape 测试
- 动态 shape 测试
- 广播测试（标量广播、维度广播）
- 数据类型测试（bf16/fp16/fp32）
- 精度测试（与 numpy 对比）
