# PadV2 算子示例代码说明

## 文件列表

### test_geir_pad_v2.cpp

GE IR 示例代码，演示如何使用 GE IR 接口构建和执行 PadV2 算子。

#### 功能说明

本示例代码展示了完整的 PadV2 算子调用流程：

1. **初始化 GE 环境**
   - 设置设备 ID
   - 创建会话

2. **构建计算图**
   - 创建 PadV2 算子节点
   - 设置输入输出描述
   - 设置属性参数

3. **准备输入数据**
   - **x**: 3x3 的 float32 tensor，数据为 [0,1,2,3,4,5,6,7,8]
   - **paddings**: [[1,1], [2,2]] 的 int32 tensor
     - paddings[0] = [1, 1] 表示在第 0 维前后各填充 1
     - paddings[1] = [2, 2] 表示在第 1 维前后各填充 2
   - **constant_values**: 标量值 0.0，用于填充

4. **执行算子**
   - 调用 RunGraph 执行计算图
   - 获取输出结果

5. **验证输出**
   - 输出 y 的 shape 为 [5, 7]（3+1+1, 3+2+2）
   - 打印部分输出数据
   - 保存输入输出到二进制文件

#### 编译说明

```bash
# 在 cannbot_generated/padv2/build 目录下执行
cd build
cmake ..
make
```

#### 运行说明

```bash
# 运行示例程序
./test_geir_pad_v2

# 程序将生成以下文件：
# - dump/ 图结构文件
# - tc_ge_irrun_test_0008_npu_input_0.bin  (输入 x)
# - tc_ge_irrun_test_0008_npu_input_1.bin  (输入 paddings)
# - tc_ge_irrun_test_0008_npu_input_2.bin  (输入 constant_values)
# - tc_ge_irrun_test_0008_npu_output_0.bin (输出 y)
```

#### 代码结构

```cpp
// 主要函数说明：

// 1. GetTime() - 获取当前时间字符串
// 2. GetDataTypeSize() - 获取数据类型大小
// 3. GenDataFloat32() - 生成 float32 测试数据
// 4. GenInt32Data() - 生成 int32 数据（用于 paddings）
// 5. GenScalarData() - 生成标量数据（用于 constant_values）
// 6. WriteDataToFile() - 写数据到文件
// 7. CreateOppInGraph() - 创建包含 PadV2 算子的计算图
// 8. main() - 主函数，执行完整流程
```

#### 输出示例

```
输入 x (3x3):
[[0, 1, 2],
 [3, 4, 5],
 [6, 7, 8]]

paddings: [[1, 1], [2, 2]]
constant_values: 0.0

输出 y (5x7):
[[0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 1, 2, 0, 0],
 [0, 0, 3, 4, 5, 0, 0],
 [0, 0, 6, 7, 8, 0, 0],
 [0, 0, 0, 0, 0, 0, 0]]
```

## 参考资料

- **参考文件**: `ops-math/conversion/strided_slice/examples/test_geir_strided_slice.cpp`
- **相关算子**: PadV3, StridedSlice
- **API 文档**: GE IR API 文档

## 注意事项

1. 需要在支持 Ascend NPU 的环境中运行
2. 需要正确安装 CANN 软件栈
3. 输入数据的 shape 和 dtype 必须与算子定义一致
4. paddings 参数必须满足约束：paddings.shape = [N, 2]，其中 N 为 x 的 rank
