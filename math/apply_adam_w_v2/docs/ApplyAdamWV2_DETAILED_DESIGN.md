# ApplyAdamWV2 设计文档

## 1. 概述

### 1.1 算子功能
ApplyAdamWV2算子实现AdamW优化器功能，用于神经网络训练中的权重更新。该算子融合了一阶动量更新、二阶动量更新和权重衰减，支持AMSGrad变体和梯度最大化模式。

### 1.2 数学公式
参见需求文档中的完整数学公式。

## 2. 架构设计（4+1 视图）

### 2.1 逻辑视图（Logical View）

```
┌─────────────────────────────────────────────────────────────┐
│                      ApplyAdamWV2 系统架构                    │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │  op_graph   │    │   op_host   │    │  op_kernel  │     │
│  │ (图模式适配) │    │ (Host侧逻辑) │    │ (Kernel实现) │     │
│  ├─────────────┤    ├─────────────┤    ├─────────────┤     │
│  │ • proto.h   │    │ • _def.cpp  │    │ • .cpp/.h   │     │
│  │             │    │ • _tiling   │    │ • _tiling_  │     │
│  │             │    │ • _infershape│    │   key.h    │     │
│  │             │    │             │    │ • _tiling_  │     │
│  │             │    │             │    │   data.h   │     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
│         │                  │                  │             │
│         └──────────────────┼──────────────────┘             │
│                            ▼                                │
│                   ┌─────────────┐                          │
│                   │   Tiling    │                          │
│                   │    Data     │                          │
│                   └─────────────┘                          │
└─────────────────────────────────────────────────────────────┘
```

**模块职责说明**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_graph** | 图模式适配，定义算子 IR 原型 | `apply_adam_w_v2_proto.h` |
| **op_host** | Host 侧逻辑：算子定义、Tiling 切分 | `_def.cpp`, `_tiling.cpp` |
| **op_kernel** | Kernel 侧实现：NPU 计算逻辑 | `.cpp`, `_dag.h`, `_tiling_key.h` |

### 2.2 开发视图（Development View）

```
apply_adam_w_v2/
├── CMakeLists.txt                    # 构建配置
├── README.md                         # 算子说明
├── docs/                             # 设计文档
│   ├── ApplyAdamWV2_REQUIREMENT_ANALYSIS.md
│   ├── ApplyAdamWV2_DETAILED_DESIGN.md
│   └── ApplyAdamWV2_TEST_DESIGN.md
├── examples/                         # 调用示例
│   └── test_aclnn_apply_adam_w_v2.cpp
├── op_api/                           # ACLNN 接口
│   ├── aclnn_apply_adam_w_v2.h
│   ├── aclnn_apply_adam_w_v2.cpp
│   ├── apply_adam_w_v2.h
│   └── apply_adam_w_v2.cpp
├── op_host/                          # Host侧实现
│   ├── apply_adam_w_v2_def.cpp      # 算子信息库
│   ├── apply_adam_w_v2_infershape.cpp # Shape推导
│   └── arch32/                       # Ascend910B架构
│       ├── apply_adam_w_v2_tiling.h
│       └── apply_adam_w_v2_tiling.cpp
├── op_kernel/                        # Kernel侧实现
│   ├── apply_adam_w_v2.cpp          # Kernel入口
│   └── arch32/                       # Ascend910B实现
│       ├── apply_adam_w_v2_dag.h
│       ├── apply_adam_w_v2_tiling_key.h
│       └── apply_adam_w_v2_tiling_struct.h
├── op_graph/                         # 图模式适配
│   └── apply_adam_w_v2_proto.h
└── tests/                            # 测试代码
    ├── ut/                           # 单元测试
    │   └── op_host/
    │       └── test_aclnn_apply_adam_w_v2.cpp
    └── st/                           # 集成测试
        └── aclnn/
            ├── CMakeLists.txt
            └── test_aclnn_apply_adam_w_v2.cpp
```

### 2.3 运行视图（Process View）

**ACLNN 调用流程**：

```
用户代码
   │
   ▼
aclnnApplyAdamWV2GetWorkspaceSize()
   │
   ├──▶ op_host/_def.cpp: 获取算子定义
   ├──▶ op_host/_tiling.cpp: 计算 Tiling 参数
   │        │
   │        └──▶ 生成 TilingData
   │
   ▼
aclnnApplyAdamWV2()
   │
   ├──▶ 加载 Kernel 二进制
   ├──▶ 传递 TilingData 到 Device
   │
   ▼
┌─────────────────────────────────────┐
│         NPU Device 执行              │
│                                     │
│  op_kernel/apply_adam_w_v2.cpp      │
│     │                               │
│     ├──▶ 读取 TilingData            │
│     ├──▶ GM → UB 数据搬运           │
│     ├──▶ 执行 AdamW 计算逻辑        │
│     └──▶ UB → GM 结果写回           │
│                                     │
└─────────────────────────────────────┘
```

### 2.4 物理视图（Physical View）

**支持的芯片型号**：

| 芯片型号 | 架构宏 | 目录标识 | 说明 |
|---------|--------|---------|------|
| Ascend910B | DAV_2201 | arch32/ | Atlas A2 训练/推理 |

### 2.5 用户视图（Use Case View）

| 调用方式 | 说明 | 适用场景 |
|---------|------|---------|
| **ACLNN 调用** | 通过 aclnn 接口直接调用 | 单算子验证、离线推理 |
| **图模式调用** | 通过 GE 图引擎调用 | 模型训练、在线推理 |

## 3. 实现方案

### 3.0 模板划分总览

**TilingKey 链接机制**：

基于参考算子 ApplyAdamW 的实现，使用 ATVOSS 框架的 ElementwiseSch 模板。

**模板参数**：
- `schMode`: 调度模式 (0 或 1)
- `amsgrad`: 是否启用 AMSGrad (0 或 1)
- `dType`: 数据类型 (FP16=1, BF16=2, FP32=3)

**模板划分表**：

| 模板编号 | TilingKey 值 | 触发条件 | 适用场景 |
|---------|-------------|---------|---------|
| **模板一** | 自动生成 | schMode=0/1, amsgrad=0, dtype=FP16 | 基础FP16无AMSGrad |
| **模板二** | 自动生成 | schMode=0/1, amsgrad=0, dtype=BF16 | 基础BF16无AMSGrad |
| **模板三** | 自动生成 | schMode=0/1, amsgrad=0, dtype=FP32 | 基础FP32无AMSGrad |
| **模板四** | 自动生成 | schMode=0/1, amsgrad=1, dtype=FP16 | FP16带AMSGrad |
| **模板五** | 自动生成 | schMode=0/1, amsgrad=1, dtype=BF16 | BF16带AMSGrad |
| **模板六** | 自动生成 | schMode=0/1, amsgrad=1, dtype=FP32 | FP32带AMSGrad |

---

### 3.1 模板一：基础计算路径（无AMSGrad）

#### 3.1.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 由 `ASCENDC_TPL_SEL_PARAM` 自动生成 |
| **触发条件** | `amsgrad == false` |
| **适用场景** | 标准 AdamW 优化器更新 |

#### 3.1.2 Host 侧 Tiling 模板参数设定

**文件**: `op_host/arch32/apply_adam_w_v2_tiling.cpp`

```cpp
#include "tiling_key_apply_adam_w_v2.h"

ge::graphStatus ApplyAdamWV2Tiling::DoElewiseTiling() {
    ElewiseBaseTiling eleBaseTiling(tilingContext_);
    auto input0Desc = tilingContext_->GetInputDesc(0);
    ge::DataType input0DType = input0Desc->GetDataType();
    
    amsgrad = ATTR_IS_FALSE;  // 无 AMSGrad
    
    if (input0DType == ge::DT_FLOAT16) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWDAG<half, float>::OpDag>(tiling_->eleBaseTilingData);
        dType = APPLY_ADAM_W_V2_TPL_FP16;
    } else if (input0DType == ge::DT_BF16) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWDAG<bfloat16_t, float>::OpDag>(tiling_->eleBaseTilingData);
        dType = APPLY_ADAM_W_V2_TPL_BF16;
    } else if (input0DType == ge::DT_FLOAT) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWDAG<float, float>::OpDag>(tiling_->eleBaseTilingData);
        dType = APPLY_ADAM_W_V2_TPL_FP32;
    }
    
    return ret;
}
```

#### 3.1.3 Kernel 侧模板实例化

**文件**: `op_kernel/apply_adam_w_v2.cpp`

```cpp
template <uint64_t schMode, uint64_t amsgrad, uint64_t dType>
__global__ __aicore__ void apply_adam_w_v2(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, 
    GM_ADDR beta1_power, GM_ADDR beta2_power, 
    GM_ADDR lr, GM_ADDR weight_decay, 
    GM_ADDR beta1, GM_ADDR beta2, 
    GM_ADDR epsilon, GM_ADDR grad, 
    GM_ADDR max_grad_norm,
    GM_ADDR var_out, GM_ADDR m_out, GM_ADDR v_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ApplyAdamWV2Ns::ApplyAdamWV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyAdamWV2Ns::ApplyAdamWV2TilingData, tilingData, tiling);
    TPipe pipe;
    
    // 无 AMSGrad 路径
    if constexpr (static_cast<int>(amsgrad) == 0) {
        ElementwiseSch<schMode, ApplyAdamWDAG<DTYPE_VAR, float>::OpDag> sch(
            &(tilingData.eleBaseTilingData), &pipe);
        sch.template SetVar<float, 0>(static_cast<float>(tilingData.maximizeFactor));
        sch.Init(var, m, v, beta1_power, beta2_power, lr, weight_decay, 
                 beta1, beta2, epsilon, grad, var_out, m_out, v_out);
        sch.Process();
    }
}
```

#### 3.1.4 API 映射（DAG 模式）

| 计算步骤 | DAG 算子 | 说明 |
|---------|---------|------|
| 梯度处理 | `CalcGt` | `gt = maximizeFactor * grad` |
| 一阶动量更新 | `CalcM` | `m_out = m * beta1 - (beta1 - 1) * gt` |
| 二阶动量更新 | `CalcV` | `v_out = v * beta2 - (beta2 - 1) * gt * gt` |
| 权重更新 | `CalcVar` | 组合计算最终权重更新 |

#### 3.1.5 数据流设计

```
GM(var, m, v, grad, scalars) 
    → UB(CopyIn + Cast to float) 
    → UB(计算) 
    → UB(Cast to original dtype + CopyOut) 
    → GM(var_out, m_out, v_out)
```

#### 3.1.6 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **UB缓冲区** | 由 EleBaseTilingData 自动管理 | 输入/输出/临时缓冲区 |

---

### 3.2 模板二：AMSGrad 计算路径

#### 3.2.1 TilingKey 与触发条件

| 项目 | 值/描述 |
|-----|--------|
| **TilingKey** | 由 `ASCENDC_TPL_SEL_PARAM` 自动生成 |
| **触发条件** | `amsgrad == true` |
| **适用场景** | AMSGrad 变体优化器更新 |

#### 3.2.2 Kernel 侧模板实例化

```cpp
// AMSGrad 路径
if constexpr (static_cast<int>(amsgrad) == 1) {
    ElementwiseSch<schMode, ApplyAdamWAmsGradDAG<DTYPE_VAR, float>::OpDag> sch(
        &(tilingData.eleBaseTilingData), &pipe);
    sch.template SetVar<float, 0>(static_cast<float>(tilingData.maximizeFactor));
    sch.Init(var, m, v, beta1_power, beta2_power, lr, weight_decay, 
             beta1, beta2, epsilon, grad, max_grad_norm, 
             var_out, m_out, v_out);
    sch.Process();
}
```

#### 3.2.3 API 映射（DAG 模式，AMSGrad）

| 计算步骤 | DAG 算子 | 说明 |
|---------|---------|------|
| 梯度处理 | `CalcGt` | 同上 |
| 一阶动量更新 | `CalcM` | 同上 |
| 二阶动量更新 | `CalcV` | 同上 |
| **v 最大值** | `Max` | `v_max = max(v_out, max_grad_norm)` |
| 权重更新 | `CalcVar` | 使用 v_max 进行计算 |

---

## 4. Kernel 模板选择

### 4.1 模板级别判定

| 算子特征 | 推荐模板级别 | 说明 |
|---------|------------|------|
| 多输入逐元素 + 复杂计算 | Level 4 | 使用 ATVOSS ElementwiseSch 框架 |

### 4.2 推荐模板及理由

**推荐模板**: ATVOSS ElementwiseSch 模板（基于参考算子实现）

**理由**:
1. 参考算子 ApplyAdamW 已验证该模板的正确性和性能
2. DAG 模式清晰表达计算流程，便于维护
3. 自动处理数据搬运和类型转换
4. 支持 FP16/BF16/FP32 多种数据类型

## 5. 性能优化

### 5.1 并行策略
- 使用 `GetBlockDim()` 动态获取可用核数
- ElementwiseSch 框架自动进行多核切分

### 5.2 流水线设计
- 由 ATVOSS 框架自动优化流水线
- 支持 schMode=0/1 两种调度模式

## 6. 构建命令

### 6.1 编译算子
```bash
cd ops-math
bash build.sh --ops=apply_adam_w_v2 --soc=Ascend910B -j8
```

### 6.2 编译并运行 UT
```bash
bash build.sh -u --ops=apply_adam_w_v2
```

## 7. 风险评估

### 7.1 API 风险
- ATVOSS 框架 API 需要确认在 ascend910b 上可用
- 需要确认 arch32 目录下的框架支持

### 7.2 精度风险
- FP16/BF16 计算需要使用 float 中间精度
- 精度验证标准：FP16 双千分之一，FP32 双万分之一

### 7.3 应对措施
1. Phase 1 先使用基础实现验证功能
2. Phase 2 验证所有数据类型和边界场景
3. Phase 3 考虑性能优化

## 8. 交付件清单

| 模块 | 文件 | 必需 | 说明 |
|------|------|------|------|
| **算子定义** | `op_host/apply_adam_w_v2_def.cpp` | ✅ | 算子信息库 |
| **Tiling** | `op_host/arch32/apply_adam_w_v2_tiling.cpp` | ✅ | Tiling切分逻辑 |
| **Tiling** | `op_host/arch32/apply_adam_w_v2_tiling.h` | ✅ | Tiling头文件 |
| **Tiling** | `op_kernel/arch32/apply_adam_w_v2_tiling_key.h` | ✅ | TilingKey定义 |
| **Tiling** | `op_kernel/arch32/apply_adam_w_v2_tiling_struct.h` | ✅ | TilingData结构体 |
| **Kernel** | `op_kernel/apply_adam_w_v2.cpp` | ✅ | Kernel入口函数 |
| **Kernel** | `op_kernel/arch32/apply_adam_w_v2_dag.h` | ✅ | DAG定义 |
| **ACLNN** | `op_api/aclnn_apply_adam_w_v2.h` | ✅ | ACLNN头文件 |
| **ACLNN** | `op_api/aclnn_apply_adam_w_v2.cpp` | ✅ | ACLNN实现 |
| **ACLNN** | `op_api/apply_adam_w_v2.h` | ✅ | L0接口头文件 |
| **ACLNN** | `op_api/apply_adam_w_v2.cpp` | ✅ | L0接口实现 |
| **图模式** | `op_graph/apply_adam_w_v2_proto.h` | 推荐 | IR定义 |
| **图模式** | `op_host/apply_adam_w_v2_infershape.cpp` | 推荐 | Shape推导 |
| **构建** | `CMakeLists.txt` | ✅ | 构建配置 |
