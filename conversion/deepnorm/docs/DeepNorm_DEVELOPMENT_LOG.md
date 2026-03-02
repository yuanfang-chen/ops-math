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

- [x] 需求分析
- [x] 设计方案
- [ ] 创建目录结构
- [ ] 实现 op_host 层
  - [ ] deepnorm_def.cpp
  - [ ] deepnorm_infershape.cpp
  - [ ] arch32/deepnorm_tiling_arch32.cpp
- [ ] 实现 op_kernel 层
  - [ ] deepnorm.cpp
  - [ ] arch32/deepnorm_tilingdata.h
  - [ ] arch32/deepnorm_tilingkey.h
  - [ ] arch32/deepnorm_kernel.h
- [ ] 实现 op_api 层
  - [ ] aclnn_deepnorm.h
  - [ ] aclnn_deepnorm.cpp
  - [ ] deepnorm.h
  - [ ] deepnorm.cpp
- [ ] 实现 op_graph 层
  - [ ] deepnorm_proto.h
- [ ] 生成配置文件
  - [ ] deepnorm_binary.json
  - [ ] deepnorm_simplified_key.ini
- [ ] 实现测试用例
  - [ ] UT 测试
  - [ ] ST 测试
- [ ] 编写文档
  - [ ] README.md
  - [ ] docs/aclnnDeepnorm.md
- [ ] 编写示例代码
  - [ ] examples/test_aclnn_deepnorm.cpp
  - [ ] examples/test_geir_deepnorm.cpp
- [ ] 编译验证
- [ ] 测试验证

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
