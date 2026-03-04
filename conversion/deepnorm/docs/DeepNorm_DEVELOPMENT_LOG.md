# DeepNorm 算子开发日志

## 开发信息

- **算子名称**: DeepNorm
- **算子类型**: conversion
- **目标芯片**: ascend910B (arch32)
- **开发时间**: 2026-02-26

## 需求总结

### 算子功能
DeepNorm 是一种深度归一化算子，结合了残差连接和归一化操作。

### 数学公式
```
步骤1: 计算融合输入
    x'_i = alpha * x_i + gx_i

步骤2: 计算均值（在归约维度上）
    mean = (1/n) * sum(x'_i)

步骤3: 计算方差和逆标准差
    var = (1/n) * sum((x'_i - mean)^2)
    rstd = sqrt(var + epsilon)

步骤4: 计算归一化输出
    y = ((x' - mean) / rstd) * gamma + beta
```

### 输入输出规格
- **输入**: x, gx, gamma, beta（4个张量）
- **输出**: mean, rstd, y（3个张量）
- **属性**: alpha（可选，默认 0.3f），epsilon（可选，默认 1e-6）

### 数据类型和格式
- **数据类型**: FLOAT, BFLOAT16, FLOAT16
- **数据格式**: ND

### 归约维度规则
- 归约维度由 beta/gamma 的形状决定
- beta/gamma 的维度就是归约维度
- 例如：x=[N,C,H,W], beta=[H,W] → 归约维度为 H,W，不归约维度为 N,C

### 输出形状说明
- `mean`: 与 x 同 rank，归约维度置为1，不归约维度与 x 相同，数据类型固定为 FLOAT
  - 例如：x=[N,C,H,W], dtype=FP16, beta=[H,W] → mean=[N,C,1,1], dtype=FP32
- `rstd`: 与 mean 同 shape 和数据类型（FLOAT）
- `y`: 与 x 同 shape 和数据类型

## 设计方案

### 模板策略
- **模板一**: AR-全载（小归约维度 R ≤ 256）
- **模板二**: AR-Col-Split（大归约维度 R > 256）

### 技术方案
- 使用归约类算子开发方法论
- 3D 抽象：(A1, R, A0)
- FP32 中间计算保证精度
- 双缓冲流水线优化

### 目录结构
```
deepnorm/
├── CMakeLists.txt
├── README.md
├── op_api/
│   ├── aclnn_deepnorm.h
│   ├── aclnn_deepnorm.cpp
│   ├── deepnorm.h
│   └── deepnorm.cpp
├── op_host/
│   ├── deepnorm_def.cpp
│   ├── deepnorm_infershape.cpp
│   ├── arch32/
│   │   ├── deepnorm_tiling_arch32.cpp
│   │   └── deepnorm_tiling_arch32.h
│   └── config/
│       └── ascend910b/
│           ├── deepnorm_binary.json
│           └── deepnorm_simplified_key.ini
├── op_kernel/
│   ├── deepnorm.cpp
│   └── arch32/
│       ├── deepnorm_tilingdata.h
│       ├── deepnorm_tilingkey.h
│       └── deepnorm_kernel.h
├── op_graph/
│   └── deepnorm_proto.h
├── docs/
│   └── DeepNorm_DETAILED_DESIGN.md
├── examples/
│   ├── test_aclnn_deepnorm.cpp
│   └── test_geir_deepnorm.cpp
└── tests/
    ├── ut/
    │   ├── op_api/
    │   │   └── test_aclnn_deepnorm.cpp
    │   └── op_host/
    │       ├── test_deepnorm_infershape.cpp
    │       └── arch32/
    │           └── test_deepnorm_tiling.cpp
    └── st/
        └── aclnnDeepnorm/
            ├── executor_aclnnDeepnorm.py
            └── all_aclnnDeepnorm.json
```

## 开发进度

### 第一阶段：设计阶段
- [x] 1.1 开发准备
- [x] 1.2 需求分析
- [x] 1.3 方案设计
- [x] 1.4 测试设计

### 第二阶段：开发阶段
- [x] 2.1 初始化算子目录 + Phase规划

#### 轨道A：算子代码开发（含UT用例）
- [x] Phase 1: 基础功能开发
  - [x] op_graph/deepnorm_proto.h
  - [x] op_host/deepnorm_def.cpp
  - [x] op_host/deepnorm_infershape.cpp
  - [x] op_host/arch32/deepnorm_tiling_arch32.cpp
  - [x] op_kernel/arch32/deepnorm_tilingkey.h
  - [x] op_kernel/arch32/deepnorm_tilingdata.h
  - [x] op_kernel/arch32/deepnorm_kernel.h
  - [x] op_kernel/deepnorm.cpp
  - [ ] Phase 1 UT用例开发
- [ ] Phase 2: 功能完善开发
  - [ ] 完善所有模板实现
  - [ ] 添加边界条件处理
  - [ ] Phase 2 UT用例开发
- [ ] Phase 3: 性能优化开发
  - [ ] 双缓冲流水线优化
  - [ ] 多核并行优化
  - [ ] Phase 3 UT用例开发

#### 轨道B：ST用例开发
- [x] Phase 1: 基础用例开发
  - [x] L0 门槛用例
- [ ] Phase 2: 完善用例开发
  - [ ] L1 功能/精度用例
- [ ] Phase 3: 性能用例开发
  - [ ] L1 性能用例

### 第三阶段：验收阶段
- [ ] 3.1 最终精度验收
- [ ] 3.2 性能达标验收

### 第四阶段：上库阶段
- [ ] 4.1 代码检视
- [ ] 4.2 开发总结

## 开发记录

### 2026-02-26
- 完成需求分析，生成需求文档 `docs/DeepNorm_REQUIREMENT_ANALYSIS.md`
- 完成详细设计，生成设计文档 `docs/DeepNorm_DETAILED_DESIGN.md`
- 完成测试设计，生成测试文档 `docs/DeepNorm_TEST_DESIGN.md`
- 更新开发日志 `docs/DeepNorm_DEVELOPMENT_LOG.md`

### 2026-02-28
- 参考im2col算子代码风格
- 需求更新：mean/rstd 输出类型固定为 FLOAT（float32）
- 更新所有相关文档：
  - docs/DeepNorm_REQUIREMENT_ANALYSIS.md
  - docs/DeepNorm_DETAILED_DESIGN.md
  - docs/DeepNorm_TEST_DESIGN.md
  - docs/DeepNorm_DEVELOPMENT_LOG.md

### 2026-03-02
- 文档重命名以符合规范：
  - DEVELOPMENT_LOG.md → DeepNorm_DEVELOPMENT_LOG.md
  - REQUIREMENTS.md → DeepNorm_REQUIREMENT_ANALYSIS.md
  - DESIGN.md → DeepNorm_DETAILED_DESIGN.md
  - TEST_DESIGN.md → DeepNorm_TEST_DESIGN.md
- 完成测试设计交付物：
  - docs/deepnorm-testcase-20260302.csv（测试用例表）
  - docs/deepnorm-testpoint-analyze-20260302.md（测试点分析表，Markdown格式）
  - 注：Excel格式需要openpyxl模块，当前环境未安装，已提供Markdown格式替代
- 创建完整目录结构：
  - op_api/
  - op_host/arch32/
  - op_host/config/ascend910b/
  - op_kernel/arch32/
  - op_graph/
  - examples/
  - tests/ut/op_api/
  - tests/ut/op_host/arch32/
  - tests/st/aclnnDeepnorm/
- 完成 Phase 1 ST 用例开发：
  - tests/st/aclnnDeepnorm/executor_aclnnDeepnorm.py（执行器脚本，含 golden 计算函数）
  - tests/st/aclnnDeepnorm/all_aclnnDeepnorm.json（L0 门槛用例，5个）
  - L0 用例覆盖：
    - 基础 shape：4D、3D、2D
    - 核心 dtype：float32、float16、bfloat16
  - Golden 计算验证通过

### 2026-03-03
- 完成 Phase 1 基础功能开发：
  - op_api/aclnn_deepnorm.h - ACLNN 接口定义
  - op_api/aclnn_deepnorm.cpp - ACLNN 接口实现
  - op_api/deepnorm.h - L0 接口定义
  - op_api/deepnorm.cpp - L0 接口实现
  - op_host/deepnorm_def.cpp - 算子注册
  - op_host/deepnorm_infershape.cpp - 形状推导
  - op_host/arch32/deepnorm_tiling_arch32.cpp - Tiling 策略
  - op_kernel/arch32/deepnorm_tilingkey.h - Tiling Key 定义
  - op_kernel/arch32/deepnorm_tilingdata.h - Tiling Data 定义
  - op_kernel/arch32/deepnorm_kernel.h - Kernel 实现
  - op_kernel/deepnorm.cpp - Kernel 入口
- ophost UT 测试全部通过（5个测试用例）
- op_api UT 测试文件已创建
