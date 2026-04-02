# asin_v3 设计文档

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | asin_v3 |
| 算子类别 | Elementwise（逐元素类） |
| 支持数据类型 | fp16 / fp32 / bf16 |
| **目标芯片** | Ascend950DT / Ascend950PR |
| **目标架构** | arch35 (DAV_3510) |

### 1.2 算子功能

计算输入张量每个元素的反正弦值（arcsin）。输入值域为 [-1, 1]，输出范围为 [-π/2, π/2]。

### 1.3 数学公式

```
out = arcsin(input) = sin⁻¹(input)
```

**特殊值处理**：
- 输入在 [-1, 1] 范围内：返回正常的反正弦值
- 输入 < -1 或 > 1：返回 NaN
- 输入 NaN：返回 NaN
- 输入 0：返回 0
- 输入 -0：返回 -0

---

## 2. 架构设计

### 2.1 逻辑视图

**模块职责**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_api** | ACLNN 接口层：对外暴露算子调用接口，处理输入校验、类型转换、内存管理 | `aclnn_asin.h`, `aclnn_asin.cpp`, `asin.h`, `asin.cpp` |
| **op_host** | Host 侧逻辑：算子定义、Tiling 切分、Shape 推导 | `asin_v3_def.cpp`, `asin_v3_tiling.cpp`, `asin_v3_infershape.cpp` |
| **op_kernel** | Kernel 侧实现：NPU 计算逻辑 | `asin_v3_arch35.cpp`, `asin_v3.h`, `asin_v3_tiling_key.h`, `asin_v3_tiling_data.h` |

**模块依赖**：

```
op_api (ACLNN接口层)
├── aclnnAsinGetWorkspaceSize() ──▶ op_host (Tiling)
└── aclnnAsin() ──▶ op_kernel (Kernel执行)
```

### 2.2 开发视图

```
asin_v3/
├── CMakeLists.txt              # 构建配置
├── README.md                   # 算子说明
├── docs/                       # 文档
│   ├── REQUIREMENT.md          # 需求分析
│   ├── DESIGN.md               # 详细设计（本文档）
│   ├── PLAN.md                 # 迭代执行计划
│   └── LOG.md                  # 开发日志
├── op_host/                    # Host侧实现
│   ├── asin_v3_def.cpp         # 算子原型注册
│   ├── asin_v3_infershape.cpp  # Shape推导
│   └── arch35/                 # Ascend950 (DAV_3510)
│       ├── asin_v3_tiling.cpp  # Tiling实现
│       └── asin_v3_tiling.h    # Tiling数据结构定义
├── op_kernel/                  # Kernel侧实现
│   ├── asin_v3_arch35.cpp      # Kernel入口
│   └── arch35/                 # Ascend950 (DAV_3510)
│       ├── asin_v3.h           # Kernel实现类
│       ├── asin_v3_tiling_key.h    # TilingKey定义
│       └── asin_v3_tiling_data.h   # TilingData定义
├── op_api/                     # ACLNN接口（复用910b实现）
│   ├── aclnn_asin.h
│   ├── aclnn_asin.cpp
│   ├── asin.h
│   └── asin.cpp
└── tests/                      # 测试代码
    ├── ut/                     # 单元测试
    └── st/                     # 集成测试
```

### 2.3 运行视图

**数据流**：

```
GM (Global Memory)
  │
  │ DataCopy (GM → UB)
  ▼
UB (Unified Buffer)
  │
  │ Asin 计算 (Vector单元)
  ▼
UB (Unified Buffer)
  │
  │ DataCopy (UB → GM)
  ▼
GM (Global Memory)
```

**执行流程**：

```
aclnnAsinGetWorkspaceSize()
     │
     ├──▶ op_host/asin_v3_def.cpp: 获取算子定义
     ├──▶ op_host/arch35/asin_v3_tiling.cpp: 计算 Tiling 参数 → 生成 TilingData
     │
     ▼
aclnnAsin()
     │
     ├──▶ 加载 Kernel 二进制
     ├──▶ 传递 TilingData 到 Device
     │
     ▼
NPU Device 执行
     ├──▶ 读取 TilingData
     ├──▶ GM → UB 数据搬运
     ├──▶ 执行 Asin 计算逻辑
     └──▶ UB → GM 结果写回
```

### 2.4 用户视图

| 调用方式 | 说明 |
|---------|------|
| **ACLNN 调用** | 通过 aclnn 接口直接调用 |

**典型使用流程**：

```
ACLNN调用: aclnnAsinGetWorkspaceSize() → 分配workspace → aclnnAsin()执行Kernel
```

---

## 3. 实现方案

### 3.1 模板划分总览

**设计原则**：
- asin 是逐元素算子，计算逻辑简单，主要差异在于数据类型和数据量大小
- 使用 Regbase 编程模式（Ascend950 特性）
- 按数据类型和 UB 切分策略划分模板

**模板参数定义**：

| 参数 | 类型 | 取值范围 | 说明 |
|-----|------|---------|------|
| D_T | DataType | {half, float, bfloat16} | 输入数据类型 |
| TILE_MODE | UINT | {0, 1} | 0=单次处理, 1=分块处理 |

**模板划分表**：

| 模板 | 触发条件 | 模板参数 | 适用场景 |
|-----|---------|---------|---------|
| 模板一 | totalLength * sizeof(T) <= UB_SIZE | `D_T={half/float/bfloat16}, TILE_MODE=0` | 小数据量，单次处理 |
| 模板二 | totalLength * sizeof(T) > UB_SIZE | `D_T={half/float/bfloat16}, TILE_MODE=1` | 大数据量，分块处理 |

**UB 容量**：Ascend950 UB 大小为 248KB

### 3.2 TilingData 结构体

**文件位置**：`op_kernel/arch35/asin_v3_tiling_data.h`

```cpp
struct AsinV3TilingData {
    uint64_t totalLength = 0;   // 总数据长度（元素个数）
    uint32_t tileLength = 0;    // 单次处理长度（元素个数）
    uint32_t tileNum = 0;       // 切分块数
    uint32_t blockDim = 0;      // AI Core 数量
};
```

---

