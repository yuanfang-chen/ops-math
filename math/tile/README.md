# Tile

## 算子描述

Tile 算子将输入张量按指定倍数在各维度重复拼接，等价于 `numpy.tile(input, multiples)` 或 PyTorch `tensor.repeat(multiples)`。

语义：`output[i0, i1, ..., iN] = input[i0 % s0, i1 % s1, ..., iN % sN]`，其中 `s0..sN` 为输入各维度大小。

## 算子规格

### 输入

| 参数名 | 数据类型 | 数据格式 | 是否必选 | 说明 |
|--------|---------|----------|---------|------|
| x | float32, float16, bfloat16, int32, int16, int8, uint8, uint16, uint32, uint64, bool, complex64 | ND | 是 | 输入张量，1-8 维 |
| multiples | int32 | ND (1-D) | 是 | 各维度重复倍数 |

### 输出

| 参数名 | 数据类型 | 数据格式 | 说明 |
|--------|---------|----------|------|
| y | 与 x 一致 | ND | 输出张量，`y.shape[i] = x.shape[i] * multiples[i]` |

### 支持的芯片型号

- Atlas A2 系列产品

## 算子约束

- 输入张量维度范围 1-8，仅支持 ND 格式
- int64、double 数据类型暂不支持
- 广播操作暂不支持
- multiples 各维度值须为正整数 (≥1)
- 输入/输出总元素数须在 int32 范围内

## 算子实现介绍

### 实现方案

Host 侧对输入 shape 和 multiples 做维度合并优化（合并 mult=1 的连续维度以扩大 innerDim），通过 `PlatformAscendC` 动态获取核数和 UB 大小，计算 tiling 参数传递给 kernel。

Kernel 侧采用模板化设计 `TileOpImpl<T>`，支持 12 种数据类型。根据运行时数据特征动态选择 5 条优化路径：

| 条件 | 路径 | 说明 |
|------|------|------|
| outerCount < blockDim 且 innerMult > 1 | ProcessSplitMult | 按 mult 维度细粒度分核 |
| innerDim 对齐且 innerMult ≥ 4 | ProcessDoubling | UB 内倍增写出 |
| outputInnerDim 可放入 UB | ProcessBuild | UB 内构建完整输出行 |
| innerDim 非对齐且很小 | ProcessGather | Gather 指令元素重排 |
| 以上均不满足 | ProcessPerRow | 逐行处理（通用兜底） |

核心优化技术：

- **Gather 元素重排**：VEC 指令绕过 32B 对齐限制，实现任意字节位置数据收集
- **UB 内倍增**：小块翻倍复制后大块写出，减少 GM 写次数
- **双 Buffer 流水线**：depth=2 TQue 让 MTE2 prefetch 与 VEC+MTE3 并行
- **多核分 mult**：outerCount 不足时按 innerMult 维度切分工作
- **维度合并**：Host 端合并 mult=1 维度扩大 innerDim

详细设计见 [算子设计文档](docs/design_doc.md)。

### 工程结构

```
tile/
├── op_host/
│   ├── tile_tiling.h          # TileTilingData 共享结构体
│   ├── tile_def.cpp           # 算子原型定义 (数据类型/格式注册)
│   ├── tile_tiling.cpp        # Host 端 tiling 计算 (IMPL_OP 注册/维度合并/平台适配)
│   └── CMakeLists.txt         # op_host 构建配置
├── op_kernel/
│   ├── tile.h                 # AscendC kernel 类声明 (TileOpImpl 模板)
│   └── tile.cpp               # kernel 入口点 (12 种类型)
├── tests/
│   ├── scripts/               # Python 测试脚本 (精度/性能/aclnn)
│   ├── cpp_tests/             # C++ 测试源码与 CMakeLists.txt
│   ├── data/                  # 预生成测试数据 (18 组 npz)
│   ├── test_report.md         # 自测报告 (精度+性能结果)
│   ├── test_guide.md          # 测试步骤指导文档
│   └── compliance_report.md   # 任务达标报告
├── docs/
│   └── design_doc.md          # 算子设计文档
├── CMakeLists.txt
└── README.md
```

## 精度与性能

### 精度

Tile 为纯数据搬运算子，精度误差恒为 0。

- 全量精度测试：12 种数据类型 × 13 种 shape = 156 组，全部通过
- aclnn 端到端验证：8 种类型 × 12 种 shape = 96 组，全部通过

### 性能

测试环境：Atlas A2 系列, blockDim=24, warmup=50, repeat=200

6 种数据类型 × 4 个基准场景 = 24 组性能对比，**全部不低于 TBE 的 95%**（实测全部超越 TBE）：

| 数据类型 | (1024²)×(2,2) | (256²×4)×(2³) | (1×1024)×(1024,1) | (128)×(8192) |
|----------|-----------|----------|------------|----------|
| float32 | 111% | 102% | 241% | 238% |
| float16 | 161% | 104% | 241% | 238% |
| int32 | 115% | 103% | 242% | 236% |
| int16 | 165% | 106% | 235% | 234% |
| int8 | 196% | 423% | 233% | 226% |
| uint8 | 184% | 412% | 227% | 232% |

最低比率 102%（float32 large_3D），最高 423%（int8 large_3D）。

## 贡献说明

本算子由计算加速智能体 KernelCAT（智子芯元(深圳)科技有限责任公司）贡献。

开源协议：CANN Open Software License Agreement Version 2.0
