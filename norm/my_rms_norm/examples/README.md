# MyRmsNorm Example

## 概述

本目录包含 MyRmsNorm 算子的示例代码，演示如何使用 ACLNN API 调用 MyRmsNorm 算子。

## 文件说明

- `test_aclnn_my_rms_norm.cpp` - 完整的 MyRmsNorm 示例代码
- `README.md` - 本说明文件

## 示例功能

示例代码演示了以下功能：

1. **环境初始化**：初始化 ACL 运行时环境
2. **数据准备**：创建输入 tensor (x, weight) 和输出 tensor (y)
3. **算子调用**：调用 MyRmsNorm 算子的两段式 API
4. **结果验证**：使用 CPU golden 实现验证 NPU 计算结果
5. **资源清理**：释放所有分配的资源

## 编译方法

### 前提条件

- CANN 8.5.0+ 已安装
- GCC 9.4.0+
- Ascend NPU 驱动已安装

### 编译步骤

```bash
# 1. 进入项目根目录
cd /path/to/ops-math_8504

# 2. 编译整个项目（包含 MyRmsNorm 算子）
bash build.sh --ops=MyRmsNorm --soc=Ascend910B -j8

# 3. 编译产物位于
#    build_out/cann-ops-math-custom_linux-aarch64.run
```

### 单独编译 Example

如果需要单独编译 example（用于测试），可以使用以下命令：

```bash
# 设置环境变量
export ASCEND_HOME=/usr/local/Ascend/ascend-toolkit
export CANN_ROOT=${ASCEND_HOME}

# 编译 example
cd norm/MyRmsNorm/examples
g++ -o test_aclnn_my_rms_norm test_aclnn_my_rms_norm.cpp \
    -I${CANN_ROOT}/include \
    -I../op_api \
    -L${CANN_ROOT}/lib64 \
    -lacl_opapi -lacl_dvpp -lascendcl \
    -std=c++17 -O2
```

## 运行方法

### 安装算子包

```bash
# 安装编译好的算子包
cd build_out
./cann-ops-math-custom_linux-aarch64.run --install
```

### 运行 Example

```bash
# 运行编译好的 example
./test_aclnn_my_rms_norm
```

### 预期输出

```
MyRmsNorm test setup complete
Batch size: 2
Hidden size: 1024
Epsilon: 1e-06
Workspace size: 0
MyRmsNorm executed successfully!

Result verification (first 10 elements):
Index   NPU Result       Golden           Difference
0       0.000000        0.000000         0.000000
1       0.009804        0.009804         0.000000
2       0.019608        0.019608         0.000000
3       0.029412        0.029412         0.000000
4       0.039216        0.039216         0.000000
5       0.049020        0.049020         0.000000
6       0.058824        0.058824         0.000000
7       0.068627        0.068627         0.000000
8       0.078431        0.078431         0.000000
9       0.088235        0.088235         0.000000

Max absolute difference: 0.000000
✓ Test PASSED (precision within threshold)
Test completed!
```

## 代码结构

### 主要函数

1. **`Init()`** - 初始化 ACL 环境
   - 初始化 ACL
   - 设置设备
   - 创建流

2. **`CreateAclTensor()`** - 创建 ACL Tensor
   - 分配设备内存
   - 拷贝 host 数据到 device
   - 创建 aclTensor 对象

3. **`MyRmsNormGolden()`** - CPU 参考实现
   - 计算 RMS (Root Mean Square)
   - 执行归一化
   - 应用权重

4. **`main()`** - 主函数
   - 准备测试数据
   - 创建输入/输出 tensor
   - 调用算子 API
   - 验证结果
   - 清理资源

### 算子调用流程

```cpp
// 1. 获取 workspace 大小
aclnnMyRmsNormGetWorkspaceSize(x, weight, epsilon, y, 
                              &workspaceSize, &executor);

// 2. 分配 workspace（如果需要）
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ...);
}

// 3. 执行算子
aclnnMyRmsNorm(workspace, workspaceSize, executor, stream);

// 4. 同步流
aclrtSynchronizeStream(stream);
```

## 测试参数

示例使用以下默认参数：

- **Batch Size**: 2
- **Hidden Size**: 1024
- **Data Type**: FP32 (ACL_FLOAT)
- **Epsilon**: 1e-6
- **Input Range**: [-0.5, 0.49]
- **Weight Range**: [0.1, 1.0]

## 修改测试参数

可以在 `main()` 函数中修改以下参数：

```cpp
const int64_t batchSize = 2;      // 修改 batch size
const int64_t hiddenSize = 1024;  // 修改 hidden size
const double epsilon = 1e-6;      // 修改 epsilon
```

## 精度验证

示例包含自动精度验证：

- 计算每个元素的绝对误差
- 输出前 10 个元素的详细比较
- 显示最大绝对误差
- 判断测试是否通过（阈值：1e-4）

## 性能测试

如需进行性能测试，可以：

1. 增大 `hiddenSize`（如 4096, 8192）
2. 增大 `batchSize`（如 16, 32, 128）
3. 使用计时 API 测量执行时间

## 故障排查

### 常见问题

1. **aclInit 失败**
   - 检查 CANN 是否正确安装
   - 检查环境变量是否设置

2. **aclrtSetDevice 失败**
   - 检查 NPU 驱动是否安装
   - 检查设备 ID 是否正确

3. **aclnnMyRmsNormGetWorkspaceSize 失败**
   - 检查 tensor shape 是否正确
   - 检查数据类型是否支持

4. **精度验证失败**
   - 检查输入数据范围
   - 调整 epsilon 参数
   - 检查 golden 实现是否正确

## 相关文档

- [MyRmsNorm 需求分析](../docs/MyRmsNorm_REQUIREMENT_ANALYSIS.md)
- [MyRmsNorm 详细设计](../docs/MyRmsNorm_DETAILED_DESIGN.md)
- [MyRmsNorm 测试设计](../docs/MyRmsNorm_TEST_DESIGN.md)
- [开发日志](../DEVELOPMENT_LOG.md)

## 许可证

Copyright (c) 2025 Huawei Technologies Co., Ltd.  
本程序基于 CANN Open Software License Agreement Version 2.0 发布。
