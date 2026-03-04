# MyApplyAdamw UT 测试说明

## 测试环境

- CANN 版本：8.5.0+
- 架构：arch32 (DAV_2201)
- 目标芯片：Ascend910B 系列

## 运行 UT 测试

### 1. 编译算子

```bash
cd ops-math
bash build.sh --pkg --soc=ascend910b --vendor_name=custom --ops=my_apply_adamw -j16
```

### 2. 运行 UT 测试

```bash
cd ops-math/math/my_apply_adamw/tests/ut/op_kernel
bash run_ut.sh
```

### 3. 查看测试结果

测试会自动生成和比较数据，输出结果如下：

```
✅ var PASSED! Max rel error: 1.23e-06, Max abs error: 2.34e-07
✅ exp_avg PASSED! Max rel error: 3.45e-06, Max abs error: 4.56e-07
✅ exp_avg_sq PASSED! Max rel error: 5.67e-06, Max abs error: 6.78e-07
Overall compare result: PASSED ✅
```

## 测试用例说明

### test_fp32_basic
- **目标**：验证 FP32 模式的正确性
- **Shape**：[32, 4, 4, 4] = 2048 元素
- **精度要求**：相对误差 < 1e-5

### test_fp16_basic
- **目标**：验证 FP16 混合精度的正确性
- **Shape**：[16, 4, 4, 4] = 1024 元素
- **精度要求**：相对误差 < 1e-3

### test_bf16_basic
- **目标**：验证 BF16 混合精度的正确性
- **Shape**：[8, 4, 4, 4] = 512 元素
- **精度要求**：相对误差 < 1e-2

## 测试数据生成

测试数据由 Python 脚本自动生成，实现了与 PyTorch AdamW 一致的参考算法：

```bash
cd my_apply_adamw_data
python3 gen_data.py '(32, 4, 4, 4)' 'float32'
```

## 精度验证

精度验证使用相对误差和绝对误差双重标准：

| 数据类型 | 相对误差阈值 | 绝对误差阈值 |
|---------|-------------|-------------|
| FP32    | 1e-5        | 1e-6        |
| FP16    | 1e-3        | 1e-4        |
| BF16    | 1e-2        | 1e-3        |

## 故障排查

### 问题1：找不到数据文件
**解决方案**：确保 `my_apply_adamw_data` 目录存在，并且有执行权限
```bash
chmod -R 755 ./my_apply_adamw_data/
```

### 问题2：精度不达标
**解决方案**：
1. 检查 golden 数据生成是否正确
2. 检查 Kernel 计算逻辑
3. 查看详细的错误信息，定位问题元素

### 问题3：编译错误
**解决方案**：
1. 检查 CANN 环境是否正确配置
2. 检查头文件路径是否正确
3. 检查 CMakeLists.txt 配置

## 联系方式

如有问题，请联系 CANNBot 开发团队。
