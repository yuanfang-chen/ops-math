# MyTensorEqual

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------------------------- | :------: |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √ |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |

## 功能说明

- 接口功能：计算两个Tensor是否有相同的大小和元素，返回一个Bool类型。
- 计算表达式：

  $$
  out = (self == other) ? True : False
  $$

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | 维度(shape) |
|--------|-----------|------|----------|----------|-------------|
| self | 输入 | 第一个输入Tensor | FLOAT16、FLOAT、BFLOAT16、INT8、UINT8、BOOL、INT16、UINT16、INT32、UINT32、INT64、UINT64 | ND | - |
| other | 输入 | 第二个输入Tensor | 同self | ND | - |
| out | 输出 | 比较结果 | BOOL | ND | [1] |

## 约束说明

- 输入Tensor维度不超过8维
- 输出Tensor的shape必须为[1]
- self和other的数据类型必须相同

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|----------|---------|------|
| aclnn调用 | test_aclnn_my_tensor_equal.cpp | 通过aclnnMyTensorEqual接口调用 |

## 编译说明

```bash
# 进入ops-math目录
cd ops-math

# 编译算子
bash build.sh --ops=my_tensor_equal --soc=Ascend910B -j8
```

## 测试说明

```bash
# 编译并执行UT
bash build.sh -u --ops=my_tensor_equal

# 执行ST测试
# 请参考tests/st目录下的测试用例
```
