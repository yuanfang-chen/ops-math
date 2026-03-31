# SilentCheck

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

- 算子功能：根据当前特征值 `val` 与绝对阈值、相对阈值比较，识别是否触发静默检测（Silent Data Analysis）相关故障；可通过 `npuAsdDetect` 控制日志、断点续训等行为。
- 每次执行后，算子会更新 `sfdaRef` 里三个数：依次为「上次用于比较的特征值」「历史最小特征值」「历史最大特征值」；并把 `stepRef` 加一，表示累计检测次数。判定结果分两级：L1 为较严重故障，L2 为较轻告警（日志、是否断点续训等由 `npuAsdDetect` 与文档约定）。
- TensorFlow / PyTorch 没有同名内置算子，这是面向昇腾训练的专用接口。
- 接口为[两段式接口](../../docs/zh/context/两段式接口.md)：先调用 `aclnnSilentCheckGetWorkspaceSize` 获取 workspace 与执行器，再调用 `aclnnSilentCheck` 在指定 Stream 上执行。

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| ------ | --------- | ---- | -------- | -------- |
| val | 输入 | 当前输入特征值 | FLOAT、FLOAT16、BFLOAT16 | ND |
| inputGradRef | 输入 | 模型输入的梯度张量 | FLOAT、FLOAT16、BFLOAT16 | ND |
| sfdaRef | 输入 | 上次检测与历史 min/max，shape 为 `[3]` | FLOAT | ND |
| stepRef | 输入 | 当前步数 step | INT64 | ND |
| cMinSteps | 输入 | 触发跳变判断的最小步数（建议 7） | INT32 | - |
| cThreshL1 | 输入 | L1 绝对阈值（建议 1000000） | FLOAT | - |
| cCoeffL1 | 输入 | L1 相对跳变阈值（建议 100000） | FLOAT | - |
| cThreshL2 | 输入 | L2 绝对阈值，需小于 cThreshL1（建议 10000） | FLOAT | - |
| cCoeffL2 | 输入 | L2 相对跳变阈值，需小于 cCoeffL1（建议 5000） | FLOAT | - |
| npuAsdDetect | 输入 | 检测模式，可取 1、2、3 | INT32 | - |
| result | 输出 | 静默检测及故障等级结果 | INT32 | ND |
| workspaceSize | 输出 | Device 侧需申请的 workspace 大小 | - | - |
| executor | 输出 | 算子执行器 | - | - |

## 约束说明

- `cThreshL1 > cThreshL2`，`cCoeffL1 > cCoeffL2`。
- aclnnSilentCheck 默认确定性实现。
- 各 Tensor 的 shape、dtype 需满足接口校验要求，详见 [aclnnSilentCheck](docs/aclnnSilentCheck.md)。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| -------- | -------- | ---- |
| aclnn 接口 | [test_aclnn_silent_check.cpp](tests/ut/op_host/test_aclnn_silent_check.cpp) | 通过 [aclnnSilentCheck](docs/aclnnSilentCheck.md) 两段式接口调用 SilentCheck 算子。 |

更完整的函数原型、入参校验错误码与示例代码见 [aclnnSilentCheck.md](docs/aclnnSilentCheck.md)。编译与运行可参考 [编译与运行样例](../../docs/zh/context/编译与运行样例.md)。
