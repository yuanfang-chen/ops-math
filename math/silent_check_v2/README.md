# SilentCheckV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                             |    ×     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品 </term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：在 [SilentCheck](../silent_check/README.md) 基础上调整判定逻辑，结合 `avgRef` 与 `stepRef`：当 `stepRef > 0` 时，用马尔可夫不等式形式阈值（`avgRef / (1 - beta1)^stepRef`）乘以 `cThreshL1` / `cThreshL2` 与 `val` 对比；当 `stepRef == 0` 时，用 `avgRef` 乘以阈值系数与 `val` 对比。仍通过 `npuAsdDetect` 控制日志与断点续训等行为。
- 无对应 TensorFlow / PyTorch 标准算子，为训练侧自定义语义。
- 接口为[两段式接口](../../docs/zh/context/两段式接口.md)：先调用 `aclnnSilentCheckV2GetWorkspaceSize`，再调用 `aclnnSilentCheckV2` 执行。

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| ------ | --------- | ---- | -------- | -------- |
| val | 输入 | 当前输入特征值 | FLOAT、FLOAT16、BFLOAT16 | ND |
| max | 输入 | 与检测相关的最大值张量（与 val 同语义类别） | FLOAT、FLOAT16、BFLOAT16 | ND |
| avgRef | 输入 | 均值/基准参考，参与阈值计算 | FLOAT、FLOAT16、BFLOAT16 | ND |
| inputGradRef | 输入 | 模型输入的梯度张量 | FLOAT、FLOAT16、BFLOAT16 | ND |
| stepRef | 输入 | 检测步数，shape 为 `[1]`，不支持负数 | INT64 | ND |
| dstSize | 输入 | 描述 inputGrad 目标形状 | INT64（aclIntArray） | - |
| dstStride | 输入 | 描述 inputGrad 目标步长 | INT64（aclIntArray） | - |
| dstOffset | 输入 | 描述 inputGrad 目标偏移 | INT64（aclIntArray） | - |
| cThreshL1 | 输入 | L1 阈值系数（建议 1000000） | FLOAT | - |
| cThreshL2 | 输入 | L2 阈值系数，需小于 cThreshL1（建议 10000） | FLOAT | - |
| beta1 | 输入 | 马尔可夫分支参数，要求 0 < beta1 < 1（建议 0.99） | FLOAT | - |
| npuAsdDetect | 输入 | 检测模式（与 V1 语义一致，详见接口文档） | INT32 | - |
| result | 输出 | 静默检测结果 | INT32 | ND |
| workspaceSize | 输出 | Device 侧需申请的 workspace 大小 | - | - |
| executor | 输出 | 算子执行器 | - | - |

## 约束说明

- `cThreshL1 > cThreshL2`；`beta1` 需满足 0 < beta1 < 1，且建议接近 1。
- aclnnSilentCheckV2 默认确定性实现。
- 各 Tensor 与 IntArray 的 shape、dtype 及参数范围需满足接口校验，详见 [aclnnSilentCheckV2](docs/aclnnSilentCheckV2.md)。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| -------- | -------- | ---- |
| aclnn 接口 | [test_aclnn_silent_check_v2.cpp](tests/ut/op_host/test_aclnn_silent_check_v2.cpp) | 通过 [aclnnSilentCheckV2](docs/aclnnSilentCheckV2.md) 两段式接口调用 SilentCheckV2 算子。 |

与 V1 的差异、完整错误码与示例代码见 [aclnnSilentCheckV2.md](docs/aclnnSilentCheckV2.md)。编译与运行可参考 [编译与运行样例](../../docs/zh/context/编译与运行样例.md)。
