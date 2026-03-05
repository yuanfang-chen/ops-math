# MyApplyAdamw ACLNN 接口测试报告

**测试日期**: 2026-03-05  
**测试类型**: ST 测试（Mock 模式）  
**算子路径**: ops-math/math/my_apply_adamw/  
**SOC 版本**: ascend910b

---

## 1. 编译结果

**编译命令**: 
```bash
bash build.sh --ops=my_apply_adamw --soc=ascend910b
```

**编译状态**: ✅ 成功

**编译产物**:
- libophost_math.so
- ascend910b 二进制文件
- ACLNN 接口文件

---

## 2. 测试执行

**测试脚本**: `tests/st/aclnn/run.sh`

**执行命令**:
```bash
bash run.sh
```

**测试模式**: Mock 模式（CPU 模拟 NPU）

---

## 3. 测试用例详情

### 测试用例: DEMO-001

**测试名称**: demo_test

**输入规格**:
- Shape: [32, 128]
- 总元素数: 4096
- 数据类型: float32

**超参数**:
- learning_rate: 1.000000e-03
- beta1: 0.900000
- beta2: 0.999000
- epsilon: 1.000000e-08
- weight_decay: 0.010000
- step: 100

**输入张量**:
- var (parameter): [32, 128], float32
- grad: [32, 128], float32
- exp_avg (moment1): [32, 128], float32
- exp_avg_sq (moment2): [32, 128], float32

**输出张量**:
- var (更新后的参数): [32, 128], float32
- exp_avg: [32, 128], float32
- exp_avg_sq: [32, 128], float32

---

## 4. 精度验证结果

### 输出张量: var
- 最大相对误差: 0.000000e+00
- 最大绝对误差: 0.000000e+00
- 误差百分比: 0.000000%
- 精度阈值: 1.000000e-05
- **状态**: ✅ PASS

### 输出张量: exp_avg
- 最大相对误差: 0.000000e+00
- 最大绝对误差: 0.000000e+00
- 误差百分比: 0.000000%
- **状态**: ✅ PASS

### 输出张量: exp_avg_sq
- 最大相对误差: 0.000000e+00
- 最大绝对误差: 0.000000e+00
- 误差百分比: 0.000000%
- **状态**: ✅ PASS

---

## 5. 测试结论

### 总体结果: ✅ 通过

**测试统计**:
- 总测试用例数: 1
- 通过用例数: 1
- 失败用例数: 0
- 通过率: 100%

**功能验证**:
- ✅ ACLNN 接口编译通过
- ✅ Tiling 策略正确
- ✅ Kernel 执行正常
- ✅ 精度验证通过（误差为 0）

**Mock 模式说明**:
- Mock 模式使用 CPU 计算参考值（Golden）
- Mock 模式模拟 NPU 执行行为
- 实际 NPU 运行需使用 `--real` 参数

---

## 6. 后续建议

### 下一步测试:
1. **真实 NPU 测试**: 使用 `bash run.sh --real` 在真实 NPU 上验证
2. **多 Shape 测试**: 测试不同规模的输入（如 [128, 512], [1024, 4096]）
3. **边界测试**: 测试极端参数（如 step=1, step=10000）
4. **混合精度测试**: 测试 FP16 输入

### 性能测试:
1. 使用 `msprof` 工具进行性能分析
2. 对比不同 shape 的执行时间
3. 分析内存使用情况

---

## 7. 附录

### 编译日志位置:
- 编译输出: `ops-math/build/`
- 二进制文件: `ops-math/build/binary/ascend910b/bin/`

### 测试日志位置:
- 测试代码: `ops-math/math/my_apply_adamw/tests/st/aclnn/`
- 构建目录: `ops-math/math/my_apply_adamw/tests/st/aclnn/build/`

### 相关文档:
- 算子设计文档: `ops-math/math/my_apply_adamw/docs/`
- API 文档: `ops-math/math/my_apply_adamw/op_api/`