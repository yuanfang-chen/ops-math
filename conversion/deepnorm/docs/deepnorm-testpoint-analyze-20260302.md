# DeepNorm 测试点分析表

| 测试点编号 | 测试类别 | 测试目的 | 输入规格 | 预期结果 | 用例设计依据 | 级别 | 用例类型 | 精度要求 | 性能要求 |
|-----------|---------|---------|---------|---------|------------|------|---------|---------|---------|
| OP-DeepNorm-function-001 | function | 验证基本功能 - 4D 输入，归约最后2维 | x=[2,3,4,5], gx=[2,3,4,5], gamma=[4,5], beta=[4,5], alpha=0.3, epsilon=1e-6 | mean=[2,3,1,1], rstd=[2,3,1,1], y=[2,3,4,5] | 基本功能验证 | L0 | ST | - | - |
| OP-DeepNorm-function-002 | function | 验证基本功能 - 3D 输入，归约最后1维 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], alpha=0.3, epsilon=1e-6 | mean=[2,3,1], rstd=[2,3,1], y=[2,3,4] | 基本功能验证 | L0 | ST | - | - |
| OP-DeepNorm-function-003 | function | 验证基本功能 - 2D 输入，归约所有维度 | x=[2,3], gx=[2,3], gamma=[2,3], beta=[2,3], alpha=0.3, epsilon=1e-6 | mean=[1,1], rstd=[1,1], y=[2,3] | 基本功能验证 | L0 | ST | - | - |
| OP-DeepNorm-function-004 | function | 验证 alpha=0 的情况 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], alpha=0.0, epsilon=1e-6 | mean=[2,3,1], rstd=[2,3,1], y=[2,3,4] | 边界值测试 | L1 | ST | - | - |
| OP-DeepNorm-function-005 | function | 验证 alpha=1 的情况 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], alpha=1.0, epsilon=1e-6 | mean=[2,3,1], rstd=[2,3,1], y=[2,3,4] | 边界值测试 | L1 | ST | - | - |
| OP-DeepNorm-function-006 | function | 验证不同 epsilon 值 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], alpha=0.3, epsilon=1e-3 | mean=[2,3,1], rstd=[2,3,1], y=[2,3,4] | 参数测试 | L1 | ST | - | - |
| OP-DeepNorm-dtype-001 | function | 验证 FLOAT32 输入类型 | x=[2,3,4] dtype=FLOAT32, gx=[2,3,4] dtype=FLOAT32, gamma=[4] dtype=FLOAT32, beta=[4] dtype=FLOAT32 | mean=[2,3,1] dtype=FLOAT32, rstd=[2,3,1] dtype=FLOAT32, y=[2,3,4] dtype=FLOAT32 | 数据类型覆盖 | L0 | ST | diff_thd=0.0001, pct_thd=0.0001 | - |
| OP-DeepNorm-dtype-002 | function | 验证 FLOAT16 输入类型 | x=[2,3,4] dtype=FLOAT16, gx=[2,3,4] dtype=FLOAT16, gamma=[4] dtype=FLOAT16, beta=[4] dtype=FLOAT16 | mean=[2,3,1] dtype=FLOAT32, rstd=[2,3,1] dtype=FLOAT32, y=[2,3,4] dtype=FLOAT16 | mean/rstd 固定为 FLOAT32 | L0 | ST | diff_thd=0.001, pct_thd=0.001 | - |
| OP-DeepNorm-dtype-003 | function | 验证 BFLOAT16 输入类型 | x=[2,3,4] dtype=BFLOAT16, gx=[2,3,4] dtype=BFLOAT16, gamma=[4] dtype=BFLOAT16, beta=[4] dtype=BFLOAT16 | mean=[2,3,1] dtype=FLOAT32, rstd=[2,3,1] dtype=FLOAT32, y=[2,3,4] dtype=BFLOAT16 | mean/rstd 固定为 FLOAT32 | L0 | ST | diff_thd=0.004, pct_thd=0.004 | - |
| OP-DeepNorm-shape-001 | function | 验证 1D 输入 | x=[10], gx=[10], gamma=[10], beta=[10] | mean=[1], rstd=[1], y=[10] | 形状覆盖 | L1 | ST | - | - |
| OP-DeepNorm-shape-002 | function | 验证 2D 输入 | x=[10,20], gx=[10,20], gamma=[20], beta=[20] | mean=[10,1], rstd=[10,1], y=[10,20] | 形状覆盖 | L1 | ST | - | - |
| OP-DeepNorm-shape-003 | function | 验证 3D 输入 | x=[10,20,30], gx=[10,20,30], gamma=[30], beta=[30] | mean=[10,20,1], rstd=[10,20,1], y=[10,20,30] | 形状覆盖 | L1 | ST | - | - |
| OP-DeepNorm-shape-004 | function | 验证 4D 输入 | x=[10,20,30,40], gx=[10,20,30,40], gamma=[30,40], beta=[30,40] | mean=[10,20,1,1], rstd=[10,20,1,1], y=[10,20,30,40] | 形状覆盖 | L1 | ST | - | - |
| OP-DeepNorm-shape-005 | function | 验证 5D 输入 | x=[10,20,30,40,50], gx=[10,20,30,40,50], gamma=[40,50], beta=[40,50] | mean=[10,20,30,1,1], rstd=[10,20,30,1,1], y=[10,20,30,40,50] | 形状覆盖 | L1 | ST | - | - |
| OP-DeepNorm-shape-006 | function | 验证归约多个维度 | x=[10,20,30,40], gx=[10,20,30,40], gamma=[20,30,40], beta=[20,30,40] | mean=[10,1,1,1], rstd=[10,1,1,1], y=[10,20,30,40] | 归约维度测试 | L1 | ST | - | - |
| OP-DeepNorm-precision-001 | precision | 验证 FLOAT32 精度 - 普通值 | x=[2,3,4] dtype=FLOAT32, 值范围[-1,1] | mean/rstd/y 精度满足要求 | 精度验证 | L1 | ST | diff_thd=0.0001, pct_thd=0.0001 | - |
| OP-DeepNorm-precision-002 | precision | 验证 FLOAT16 精度 - 普通值 | x=[2,3,4] dtype=FLOAT16, 值范围[-1,1] | mean/rstd/y 精度满足要求 | 精度验证 | L1 | ST | diff_thd=0.001, pct_thd=0.001 | - |
| OP-DeepNorm-precision-003 | precision | 验证 BFLOAT16 精度 - 普通值 | x=[2,3,4] dtype=BFLOAT16, 值范围[-1,1] | mean/rstd/y 精度满足要求 | 精度验证 | L1 | ST | diff_thd=0.004, pct_thd=0.004 | - |
| OP-DeepNorm-precision-004 | precision | 验证接近0的精度 | x=[2,3,4] dtype=FLOAT32, 值范围[1e-7,1e-5] | mean/rstd/y 精度满足要求 | 精度临界点测试 | L1 | ST | diff_thd=0.0001, pct_thd=0.0001 | - |
| OP-DeepNorm-precision-005 | precision | 验证极大值精度 | x=[2,3,4] dtype=FLOAT32, 值范围[1e5,1e6] | mean/rstd/y 精度满足要求 | 精度临界点测试 | L1 | ST | diff_thd=0.0001, pct_thd=0.0001 | - |
| OP-DeepNorm-performance-001 | performance | 验证小数据量性能 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4] | 性能达标 | 性能测试 | L1 | ST | - | ≥ 910B 基准性能 |
| OP-DeepNorm-performance-002 | performance | 验证中等数据量性能 | x=[32,64,128], gx=[32,64,128], gamma=[128], beta=[128] | 性能达标 | 性能测试 | L1 | ST | - | ≥ 910B 基准性能 |
| OP-DeepNorm-performance-003 | performance | 验证大数据量性能 | x=[128,256,512], gx=[128,256,512], gamma=[512], beta=[512] | 性能达标 | 性能测试 | L1 | ST | - | ≥ 910B 基准性能 |
| OP-DeepNorm-exception-001 | exception | 验证 x 和 gx 形状不匹配 | x=[2,3,4], gx=[2,3], gamma=[4], beta=[4] | 返回错误码 ACLNN_ERR_PARAM_INVALID | 形状约束测试 | L2 | UT | - | - |
| OP-DeepNorm-exception-002 | exception | 验证 gamma 和 beta 形状不匹配 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4,5] | 返回错误码 ACLNN_ERR_PARAM_INVALID | 形状约束测试 | L2 | UT | - | - |
| OP-DeepNorm-exception-003 | exception | 验证 gamma 和 x 维度数不匹配 | x=[2,3,4], gx=[2,3,4], gamma=[4,5], beta=[4,5] | 返回错误码 ACLNN_ERR_PARAM_PARAM_INVALID | 形状约束测试 | L2 | UT | - | - |
| OP-DeepNorm-exception-004 | exception | 验证数据类型不匹配 | x=[2,3,4] dtype=FLOAT32, gx=[2,3,4] dtype=FLOAT16, gamma=[4] dtype=FLOAT32, beta=[4] dtype=FLOAT32 | 返回错误码 ACLNN_ERR_PARAM_INVALID | 数据类型约束测试 | L2 | UT | - | - |
| OP-DeepNorm-exception-005 | exception | 验证 alpha 超出范围 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], alpha=1.5 | 返回错误码 ACLNN_ERR_PARAM_INVALID | 数值范围测试 | L2 | UT | - | - |
| OP-DeepNorm-exception-006 | exception | 验证 alpha 小于0 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], alpha=-0.1 | 返回错误码 ACLNN_ERR_PARAM_INVALID | 数值范围测试 | L2 | UT | - | - |
| OP-DeepNorm-exception-007 | exception | 验证 epsilon 小于等于0 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], epsilon=0 | 返回错误码 ACLNN_ERR_PARAM_INVALID | 数值范围测试 | L2 | UT | - | - |
| OP-DeepNorm-exception-008 | exception | 验证 epsilon 为负数 | x=[2,3,4], gx=[2,3,4], gamma=[4], beta=[4], epsilon=-1e-6 | 返回错误码 ACLNN_ERR_PARAM_INVALID | 数值范围测试 | L2 | UT | - | - |
| OP-DeepNorm-exception-009 | exception | 验证空 tensor | x=[], gx=[], gamma=[], beta=[] | 返回错误码 ACLNN_ERR_PARAM_INVALID | 空tensor测试 | L2 | UT | - | - |
| OP-DeepNorm-exception-010 | exception | 验证维度值为0 | x=[2,0,4], gx=[2,0,4], gamma=[0,4], beta=[0,4] | 返回错误码 ACLNN_ERR_PARAM_INVALID | 维度值测试 | L2 | UT | - | - |

## 测试点统计

### 正常场景测试点（L0/L1）

| 测试类别 | 测试点数量 |
|---------|-----------|
| 功能测试 | 6 |
| 数据类型测试 | 3 |
| 形状测试 | 6 |
| 精度测试 | 5 |
| 性能测试 | 3 |
| **小计** | **23** |

### 异常场景测试点（L2）

| 测试类别 | 测试点数量 |
|---------|-----------|
| 参数校验异常 | 8 |
| 边界条件异常 | 2 |
| **小计** | **10** |

### 总计

| 场景类型 | 测试点数量 |
|---------|-----------|
| 正常场景（L0/L1） | 23 |
| 异常场景（L2） | 10 |
| **总计** | **33** |

## 用例级别说明

| 级别 | 定义 | 覆盖目标 | 用例数范围 | 使用场景 |
|------|------|---------|-----------|---------|
| L0 | 门槛用例 | 核心功能直通，覆盖所有参数 | ≤ 50 | ST（正常场景） |
| L1 | 功能/精度/性能 | BC 组合测试，正常+典型边界+DFX | 500 ~ 700 | ST（正常场景） |
| L2 | 异常用例 | 异常测试场景 | ≤ 50 | UT（异常场景） |

## 精度标准

| 数据类型 | diff_thd | pct_thd | 说明 |
|----------|----------|---------|------|
| FLOAT16 | 0.001 | 0.001 | 半精度浮点 |
| BFLOAT16 | 0.004 | 0.004 | 脑浮点 |
| FLOAT32 | 0.0001 | 0.0001 | 单精度浮点 |

## 性能标准

| 数据量 | 性能要求 | 说明 |
|--------|---------|------|
| 小数据量（< 1K 元素） | ≥ 910B 基准性能 | 单 case 底线 ≥0.5x 竞品 |
| 中等数据量（1K ~ 100K 元）） | ≥ 910B 基准性能 | 单 case 底线 ≥0.8x 竞品 |
| 大数据量（> 100K 元素） | ≥ 910B 基准性能 | 单 case 底线 ≥0.8x 竞品 |