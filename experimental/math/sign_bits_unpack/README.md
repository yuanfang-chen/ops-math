# SignBitsUnpack 算子 Ascend C 实现

## 算子简介

SignBitsUnpack算子用于将uint8类型的1位Adam优化器状态数据拆包为float16或float32类型。

### 功能说明
- 将uint8类型1位Adam拆包为float32或者float16
- 支持空tensor场景
- 支持非连续的Tensor
- 默认确定性实现

### 输入输出

| 名称 | 类别 | dtype | format | shape | 介绍 |
|------|------|-------|--------|-------|------|
| self | 输入 | UINT8 | ND | all | 计算输入：1D张量，包含打包的符号位数据 |
| size | 输入 | INT64 | - | scalar | reshape时输出张量的第一个维度 |
| dtype | 输入 | - | - | scalar | 量化输出Tensor的数据类型，支持ACL_FLOAT16、ACL_FLOAT |
| out | 输出 | FLOAT16/FLOAT | ND | 由size决定 | 计算输出：解包后的float数据 |

## 目录结构

```
sign_bits_unpack/
├── op_host/          # Host侧tiling实现
├── kernel/           # Kernel侧Ascend C实现
├── tests/            # 测试代码
├── docs/             # 文档
└── README.md         # 本文件
```

## 开发环境

- 适配硬件：Atlas A2 训练系列产品
- 开发语言：Ascend C
- CANN版本：算子开源仓指定版本

## 编译与运行

（待补充）

## 测试

（待补充）

## 参考资料

- [Ascend C算子开发文档](https://www.hiascend.com/document-scene/zh/devScene/operatordev/index.html)
- [昇腾算子开源仓](https://gitcode.com/cann/ops-math)
