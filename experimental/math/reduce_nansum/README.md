# ReduceNansum

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A2 训练系列产品/Atlas A2 推理系列产品|√|

## 功能说明

- 算子功能：对输入Tensor沿指定维度计算元素之和，忽略NaN值。

- 计算公式：

$$
y = \sum_{i} x_i, \quad \text{其中 } x_i \text{ 为非NaN值}
$$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>待进行reduce_nansum计算的入参</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axes</td>
      <td>属性</td>
      <td>指定要缩减的维度</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepdims</td>
      <td>属性</td>
      <td>是否保持缩减后的维度，默认为false</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>reduce_nansum计算的出参</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 支持的输入shape：2维tensor
- 支持的缩减维度：0（按行缩减）、1（按列缩减）或-1（全部缩减）

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_reduce_nansum](./examples/test_aclnn_reduce_nansum.cpp) | 通过[aclnnReduceNansum](./docs/aclnnReduceNansum.md)接口方式调用ReduceNansum算子。 |

## 代码结构说明

```
reduce_nansum/
├── op_host/                 # host侧代码
│   ├── config/              # 平台配置文件
│   │   ├── ascend910_93/    # ascend910_93平台配置
│   │   └── ascend910b/      # ascend910b平台配置
│   ├── reduce_nansum_def.cpp        # 算子定义
│   ├── reduce_nansum_infershape.cpp # 形状推导
│   ├── reduce_nansum_tiling.cpp     # tiling计算
│   └── reduce_nansum_tiling.h       # tiling数据结构定义
├── op_kernel/               # kernel侧代码
│   ├── reduce_nansum.cpp    # kernel实现
│   └── reduce_nansum.h      # kernel头文件
├── op_api/                  # API接口
│   ├── aclnn_reduce_nansum.cpp
│   ├── aclnn_reduce_nansum.h
│   ├── reduce_nansum.cpp
│   └── reduce_nansum.h
├── tests/                   # 测试代码
│   └── ut/
│       ├── op_host/         # host侧单元测试
│       └── op_kernel/       # kernel侧单元测试
├── examples/                # 示例代码
├── docs/                    # 文档
└── README.md
```

### 代码结构优化说明

本算子已按照CANN标准规范进行代码结构优化，主要改进包括：

1. **统一tiling定义**：tiling数据结构定义从op_kernel迁移至op_host，使用CANN标准宏（BEGIN_TILING_DATA_DEF、TILING_DATA_FIELD_DEF、END_TILING_DATA_DEF）进行定义
2. **简化op_kernel结构**：op_kernel目录仅保留.cpp和.h两个核心文件，移除tiling相关定义文件
3. **补充完整测试**：添加了完整的单元测试，包括infershape测试、tiling测试和kernel功能测试
4. **添加平台配置**：为ascend910_93和ascend910b平台添加了binary.json和simplified_key.ini配置文件

### 测试说明

- **op_host测试**：包含形状推导和tiling计算的单元测试
- **op_kernel测试**：包含kernel功能的单元测试，支持float32、float16、bfloat16三种数据类型
- 测试数据生成：使用gen_data.py生成包含NaN和Inf值的测试数据
- 结果对比：使用compare_data.py对比kernel输出与golden数据

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| enkilee | 个人开发者 | ReduceNansum | 2025/03/19 | ReduceNansum算子适配开源仓 |
