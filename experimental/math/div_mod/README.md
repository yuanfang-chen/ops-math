# DivMod

<!--
目的：用户侧算子说明与使用提示。
原因：记录 DivMod 语义、约束与示例入口。
时间：2026-01-23。
-->

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas A2 训练/推理系列（ascend910b）</term> | √ |
| 其他平台 | 未验证 |

## 功能说明

- 算子功能：同时输出除法的商与余数，遵循向下取整（Floor Division）规则。

- 计算公式：

  $$
  q_i = \lfloor \frac{x_i}{y_i} \rfloor,\quad r_i = x_i - q_i \times y_i
  $$

## 参数说明

| 参数 | 角色 | 说明 | 类型 | 格式 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | 被除数 | `FLOAT16` / `FLOAT` | `ND` |
| `y` | 输入 | 除数 | `FLOAT16` / `FLOAT` | `ND` |
| `q` | 输出 | 商 | `FLOAT16` / `FLOAT` | `ND` |
| `r` | 输出 | 余数 | `FLOAT16` / `FLOAT` | `ND` |

## 约束说明

- 仅支持同 shape 输入：`x.shape == y.shape`，不支持广播（Broadcasting）。
- float16 路径使用 float32 中间计算以提升精度。
- 除数为 0 时，结果遵循硬件浮点行为（可能出现 Inf/NaN）。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| --- | --- | --- |
| aclnn 调用 | [test_aclnn_div_mod](examples/test_aclnn_div_mod.cpp) | 通过 aclnn 接口调用 DivMod 算子。 |
