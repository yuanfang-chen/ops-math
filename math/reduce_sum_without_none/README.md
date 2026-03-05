# ReduceSumWithoutNone

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √     |

## 功能说明

算子功能：返回给定维度中输入张量每行的和，自动跳过 NaN 值。对标 PyTorch 的 `torch.nansum` 函数。

**核心特性**：
- **NaN 过滤**：求和时自动跳过 NaN 值，NaN 不参与计算
- **归约维度**：支持沿任意轴或多个轴进行归约
- **维度保持**：支持 keep_dims 参数控制输出形状
- **全 NaN 处理**：如果归约维度上所有值都是 NaN，则返回 0
- **空 axes 支持**：当 axes 为空时，对所有轴做归约

## 参数说明

  - x（aclTensor*, 计算输入）：Device侧的aclTensor，shape支持1-3维，支持[非连续的Tensor](../../docs/zh/context/非连续的Tensor.md)，[数据格式](../../docs/zh/context/数据格式.md)支持ND。
    - 数据类型支持FLOAT16、FLOAT32、BFLOAT16。

  - axes（aclTensor*, 计算输入）：Device侧的aclTensor，指定reduce维度，数据类型支持INT32、INT64，取值范围为[-x.dim(), x.dim()-1]，值不能重复。

  - keep_dims（bool, 计算输入）：Host侧的BOOL值，指定是否在输出张量中保留输入张量的维度，默认值为false。

  - y（aclTensor*, 计算输出）：Device侧的aclTensor，支持[非连续的Tensor](../../docs/zh/context/非连续的Tensor.md)，[数据格式](../../docs/zh/context/数据格式.md)支持ND。
    - 数据类型与 x 相同。

## 约束说明

- **输入维度限制**：仅支持 1D ~ 3D 张量
- **axes 约束**：
  - axes 必须为 1D 张量
  - axes 中的值不能重复
  - 支持负索引（-1 表示最后一维）
  - 空 axes 表示对所有轴做归约
- **NaN 处理**：
  - NaN 值在计算时被跳过，不参与求和
  - 若归约维度上所有值都是 NaN，输出为 0
  - Inf 和 -Inf 不视为 NaN，正常参与计算
- **精度要求**：
  - FP16/BF16: 相对误差 ≤ 1e-3
  - FP32: 相对误差 ≤ 1e-4

## 调用示例

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口 | [test_aclnn_reduce_sum_without_none](./examples/test_aclnn_reduce_sum_without_none.cpp) | 通过 aclnnReduceSumWithoutNone 接口方式调用 ReduceSumWithoutNone 算子。 |

## 数学公式

```
y = sum(x[i] where x[i] != NaN)

特殊场景：
- 全 NaN：y = 0
- 空 axes：对所有轴归约
- 包含 Inf：Inf 不视为 NaN，正常参与计算
```
