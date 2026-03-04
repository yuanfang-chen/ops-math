# MyTensorEqual 设计文档

## 1. 概述

### 1.1 算子功能
计算两个Tensor是否有相同的大小和元素值，返回一个Bool类型结果。

- 如果两个Tensor的shape相同且所有元素值都相等，返回True
- 否则返回False

### 1.2 数学公式

$$
out = (self == other) ? True : False
$$

### 1.3 数据类型支持

**当前支持的数据类型（arch32 架构）**：

| 类型 | 精度 | 实现方案 | 说明 |
|------|------|---------|------|
| **half (FP16)** | 浮点精度 | Sub→Abs→ReduceMax | 浮点运算 |
| **float (FP32)** | 浮点精度 | Sub→Abs→ReduceMax | 浮点运算 |
| **int8_t** | 完全无损 | Cast→half→Sub→Abs→ReduceMax | half 可精确表示 ±2048，int8 范围 -128~127 |
| **int16_t** | 完全无损 | Sub(int)→Cast→float→Abs→ReduceMax | 先整数减法，再转 float |
| **int32_t** | 几乎无损 | Sub(int)→Cast→float→Abs→ReduceMax | 差值 < 2^24 时完全无损 |

**不支持的数据类型（arch32 架构限制）**：

| 类型 | 不支持原因 | 解决方案 |
|------|-----------|---------|
| **bool** | arch32 Cast API 不支持 bool 类型转换；Reinterpret 方案不可行（比特位相同但数值不同） | 使用 arch35 架构 |
| **uint8_t** | arch32 Cast API 不支持无符号整型；Reinterpret 方案不可行（符号位错误） | 使用 arch35 架构 |
| **uint16_t** | arch32 Cast API 不支持无符号整型；Reinterpret 方案不可行（符号位错误） | 使用 arch35 架构 |
| **uint32_t** | arch32 Cast API 不支持无符号整型；Reinterpret 方案不可行（符号位错误） | 使用 arch35 架构 |
| **uint64_t** | arch32 Cast API 不支持 64 位整型；Reinterpret 方案不可行（字节序、拆分顺序复杂） | 使用 arch35 架构 |
| **int64_t** | arch32 Cast API 不支持 64 位整型；Reinterpret 方案不可行（字节序、拆分顺序复杂） | 使用 arch35 架构 |
| **BF16** | arch32 DataCopy 可能不支持 BF16；Reinterpret 方案不可行（比特位相同但数值不同） | 可选方案：Cast→float（无损）或使用 arch35 |

**精度说明**：

1. **int8_t**：
   - 范围：-128 到 +127
   - half 精确范围：±2048
   - 结论：完全在 half 精确范围内，无精度损失 ✅

2. **int16_t**：
   - 范围：-32,768 到 +32,767
   - 方案：先整数减法（无精度损失），再 Cast 到 float
   - float 精确范围：±2^24
   - 结论：完全无精度损失 ✅

3. **int32_t**：
   - 范围：±2^31
   - 方案：先整数减法（无精度损失），再 Cast 到 float
   - float 精确范围：±2^24
   - 结论：对于 |差值| < 2^24，完全无精度损失 ✅

**关键创新**：优化 Cast 时机
- **旧方案**：先 Cast → 再 Sub（Cast 时丢失精度）
- **新方案**：先 Sub → 再 Cast（Sub 时无精度损失）
- **优势**：充分利用整数运算的精确性，大幅提升精度

## 2. 架构设计（4+1 视图）

### 2.1 逻辑视图（Logical View）

```
┌─────────────────────────────────────────────────────────────┐
│                      算子系统架构                            │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │  op_graph   │    │   op_host   │    │  op_kernel  │     │
│  │ (图模式适配) │    │ (Host侧逻辑) │    │ (Kernel实现) │     │
│  ├─────────────┤    ├─────────────┤    ├─────────────┤     │
│  │ • proto.h   │    │ • _def.cpp  │    │ • .cpp/.h   │     │
│  │ • graph_    │    │ • _tiling   │    │ _tiling_    │     │
│  │   infer.cpp │    │ • _infershape│    │   data.h    │     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
└─────────────────────────────────────────────────────────────┘
```

**模块职责说明**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_graph** | 图模式适配，定义算子 IR 原型和类型推导 | `my_tensor_equal_proto.h`, `my_tensor_equal_graph_infer.cpp` |
| **op_host** | Host 侧逻辑：算子定义、Tiling 切分、Shape 推导 | `my_tensor_equal_def.cpp`, `my_tensor_equal_tiling.cpp` |
| **op_kernel** | Kernel 侧实现：NPU 计算逻辑 | `my_tensor_equal.cpp`, `my_tensor_equal.h` |

### 2.2 开发视图（Development View）

```
MyTensorEqual/
├── CMakeLists.txt              # 构建配置
├── README.md                   # 算子说明
├── examples/                   # 调用示例
│   └── test_aclnn_my_tensor_equal.cpp
├── op_host/                    # Host侧实现
│   ├── my_tensor_equal_def.cpp    # 算子信息库
│   ├── my_tensor_equal_tiling.cpp # Tiling实现
│   ├── my_tensor_equal_tiling.h
│   ├── arch32/                    # Ascend910B架构Tiling
│   │   ├── my_tensor_equal_tiling_arch32.cpp
│   │   └── my_tensor_equal_tiling_arch32.h
│   └── op_api/
│       ├── aclnn_my_tensor_equal.h
│       └── aclnn_my_tensor_equal.cpp
├── op_kernel/                  # Kernel侧实现
│   ├── my_tensor_equal.cpp        # Kernel入口
│   ├── arch32/
│   │   └── my_tensor_equal.h      # Kernel类实现
│   └── my_tensor_equal_tiling_data.h  # TilingData结构体
├── op_graph/                   # 图模式适配
│   └── my_tensor_equal_proto.h
└── tests/                      # 测试代码
    ├── ut/                     # 单元测试
    └── st/                     # 集成测试
```

### 2.3 运行视图（Process View）

**运行时数据流**：

```
┌─────────────────────────────────────────────────────────────┐
│                    ACLNN 调用流程                            │
├─────────────────────────────────────────────────────────────┤
│  用户代码                                                    │
│     │                                                       │
│     ▼                                                       │
│  aclnnMyTensorEqualGetWorkspaceSize()                       │
│     │                                                       │
│     ├──▶ op_host/_def.cpp: 获取算子定义                      │
│     ├──▶ op_host/_tiling.cpp: 计算 Tiling 参数               │
│     │        │                                              │
│     │        └──▶ 生成 TilingData                           │
│     │                                                       │
│     ▼                                                       │
│  aclnnMyTensorEqual()                                       │
│     │                                                       │
│     ├──▶ 加载 Kernel 二进制                                  │
│     ├──▶ 传递 TilingData 到 Device                          │
│     │                                                       │
│     ▼                                                       │
│  ┌─────────────────────────────────────┐                   │
│  │         NPU Device 执行              │                   │
│  │                                     │                   │
│  │  op_kernel/my_tensor_equal.cpp      │                   │
│  │     │                               │                   │
│  │     ├──▶ 读取 TilingData            │                   │
│  │     ├──▶ GM → UB 数据搬运           │                   │
│  │     ├──▶ 逐元素比较                 │                   │
│  │     ├──▶ Reduce归约                 │                   │
│  │     └──▶ 写回结果                   │                   │
│  │                                     │                   │
│  └─────────────────────────────────────┘                   │
│     │                                                       │
│     ▼                                                       │
│  返回BOOL结果                                                │
└─────────────────────────────────────────────────────────────┘
```

**Kernel 内部执行流程**：

```
GM (Global Memory)
  │
  │ DataCopy (GM → UB) - 双输入同时搬运
  ▼
UB (Unified Buffer)
  │
  │ Compare (x == y?) - 逐元素比较
  │ Reduce (OR归约) - 检测是否有不等的元素
  ▼
UB (Unified Buffer)
  │
  │ DataCopy (UB → GM) - 写回BOOL结果
  ▼
GM (Global Memory)
```

### 2.4 物理视图（Physical View）

**支持的芯片型号**：

| 芯片型号 | 架构宏 | 目录标识 | 说明 |
|---------|--------|---------|------|
| Ascend910B | DAV_2201 | arch32/ | Atlas A2 训练/推理 |
| Ascend910_93 | DAV_2201 | arch32/ | Atlas A3 推理 |

### 2.5 用户视图（Use Case View）

**调用方式**：

| 调用方式 | 说明 | 适用场景 |
|---------|------|---------|
| **ACLNN 调用** | 通过 aclnn 接口直接调用 | 单算子验证、离线推理 |
| **图模式调用** | 通过 GE 图引擎调用 | 模型训练、在线推理 |

## 3. 实现方案

### 3.0 模板划分总览

**TilingKey划分**：

| TilingKey | 值 | 触发条件 | 说明 |
|-----------|-----|---------|------|
| EMPTY_SHAPE | 101 | inputShapeSize == 0 | 空Tensor |
| DIFFER_SHAPE | 111 | inputXShape != inputYShape | shape不同 |
| NORMAL_SHAPE | 121 | 正常情况 | 正常比较 |

### 3.1 模板一：正常计算路径 (TilingKey=121)

#### 3.1.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 121 |
| **触发条件** | inputXShape == inputYShape && inputShapeSize > 0 |
| **适用场景** | 正常的Tensor比较场景 |

#### 3.1.2 API 映射

| 计算步骤 | Ascend C API | 说明 |
|---------|-------------|------|
| 数据搬入 | DataCopyPad | GM → UB，双输入同时搬运 |
| 逐元素比较 | Compare<CMPMODE::NE> | 比较是否不等 |
| 归约 | ReduceMax | 检测是否有不等的元素 |
| 结果写回 | SetValue | 写回BOOL结果到GM |

#### 3.1.3 数据流设计

```
1. DataCopyPad: GM(input_x) → UB(xLocal)
   DataCopyPad: GM(input_y) → UB(yLocal)
2. Compare: UB(xLocal) vs UB(yLocal) → mask(不等的位置)
3. ReduceMax: mask → 单个值(是否有不等的元素)
4. SetValue: 结果写入 GM(output_z)
```

#### 3.1.4 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **输入X UB** | `ubFactor * sizeof(T)` | 单次搬入x数据块大小 |
| **输入Y UB** | `ubFactor * sizeof(T)` | 单次搬入y数据块大小 |
| **结果缓冲区** | 256 bytes | 存储比较结果 |
| **临时缓冲区** | 256 bytes | 累加结果 |

### 3.2 模板二：Shape不同路径 (TilingKey=111)

#### 3.2.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 111 |
| **触发条件** | inputXShape != inputYShape |
| **适用场景** | 两个Tensor shape不同，直接返回False |

#### 3.2.2 实现逻辑

- 直接将输出设为0（False）
- 不执行实际的元素比较

### 3.3 模板三：空Shape路径 (TilingKey=101)

#### 3.3.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 101 |
| **触发条件** | inputShapeSize == 0 |
| **适用场景** | 空Tensor，返回True |

#### 3.3.2 实现逻辑

- 直接将输出设为1（True）
- 不执行实际的元素比较

## 4. Kernel 模板选择

### 4.1 模板级别判定

| 算子特征 | 推荐模板级别 | 说明 |
|---------|------------|------|
| 多输入逐元素比较 + 归约 | Level 2 | 需考虑归约、多核切分 |

### 4.2 推荐模板及理由

**推荐模板**: Level 2（参考 ops-math/math/tensor_equal）

**理由**:
1. 需要处理两个输入Tensor
2. 需要逐元素比较
3. 需要全局归约（检测是否有不等的元素）
4. 需要多核切分以提高性能

## 5. 性能优化

### 5.1 并行策略

- **多核切分**：将输入数据按核数切分，每个核处理一部分数据
- **最小处理单元**：每个核至少处理2048个元素，避免小数据场景核数过多
- **双缓冲**：使用双缓冲机制，隐藏数据搬运延迟

### 5.2 流水线设计

```
CopyIn(0) ──────────────────────────────────────────────────▶
         │
         │ CopyIn(1)
         │──────────────────────────────────────────────────▶
         │         │
         │         │ Compute(0)
         │         │────────────────────────────────────────▶
         │         │         │
         │         │         │ Compute(1)
         │         │         │──────────────────────────────▶
```

## 6. 构建命令

### 6.1 编译算子
```bash
# 进入算子仓根目录
cd ops-math

# 编译单个算子
bash build.sh --ops=my_tensor_equal --soc=Ascend910B -j8
```

### 6.2 编译并运行 UT
```bash
# 编译并执行 UT
bash build.sh -u --ops=my_tensor_equal
```

## 7. 风险评估

### 7.1 API 风险
- MicroAPI使用需确认架构兼容性（arch32）
- Compare API需确认支持的dtype范围

### 7.2 精度风险
- 输出为BOOL类型，无精度误差
- 需确保比较逻辑正确

### 7.3 应对措施
- 参考tensor_equal的实现，确保API使用正确
- 测试覆盖所有支持的dtype

## 8. 交付件清单

| 模块 | 文件 | 必需 | 说明 |
|------|------|------|------|
| **算子定义** | `op_host/my_tensor_equal_def.cpp` | ✅ | 算子信息库 |
| **Tiling** | `op_host/arch32/my_tensor_equal_tiling_arch32.cpp` | ✅ | Tiling切分逻辑 |
| **Tiling** | `op_kernel/my_tensor_equal_tiling_data.h` | ✅ | TilingData结构体 |
| **Kernel** | `op_kernel/my_tensor_equal.cpp` | ✅ | Kernel入口函数 |
| **Kernel** | `op_kernel/arch32/my_tensor_equal.h` | ✅ | Kernel类实现 |
| **op_api** | `op_host/op_api/aclnn_my_tensor_equal.h` | ✅ | ACLNN接口头文件 |
| **op_api** | `op_host/op_api/aclnn_my_tensor_equal.cpp` | ✅ | ACLNN接口实现 |
| **构建** | `CMakeLists.txt` | ✅ | 构建配置 |
| **示例** | `examples/test_aclnn_my_tensor_equal.cpp` | ✅ | 调用示例 |

## 9. 参考算子

- **ops-math/math/tensor_equal**：功能相同的已有算子，作为主要参考
- **Torch torch.equal**：对标算子
