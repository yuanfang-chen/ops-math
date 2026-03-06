# PadV2 算子图优化原型说明

## 文件列表

### pad_v2_proto.h

PadV2 算子的图优化原型定义文件，用于定义算子在计算图中的输入、输出和属性。

#### 功能说明

本文件定义了 PadV2 算子在图优化阶段的 IR 原型，包括：

1. **算子注册**
   - 算子名称：PadV2
   - 算子类型：REG_OP

2. **输入定义**
   - **x**: 输入 tensor，支持 BasicType 及新数据类型
   - **paddings**: padding 大小，类型为 IndexNumberType (int32/int64)
   - **constant_values**: 可选输入，填充值，类型与 x 相同

3. **输出定义**
   - **y**: 输出 tensor，类型与 x 相同

4. **属性定义**
   - **mode**: 字符串类型，默认值 "constant"，表示填充模式

#### 算子原型

```cpp
REG_OP(PadV2)
    .INPUT(x, TensorType({TensorType::BasicType(), DT_BOOL, DT_HIFLOAT8, ...}))
    .INPUT(paddings, TensorType::IndexNumberType())
    .OPTIONAL_INPUT(constant_values, TensorType({...}))
    .OUTPUT(y, TensorType({...}))
    .ATTR(mode, String, "constant")
    .OP_END_FACTORY_REG(PadV2)
```

#### 数据类型支持

**x 和 y 支持的数据类型**：
- 基础类型：float16, bfloat16, float32, double, int32, uint8, int16, int8, int64, ...
- 复数类型：complex64, complex128
- 量化类型：qint8, quint8, qint32, qint16, quint16
- 无符号类型：uint16, uint32, uint64
- 新数据类型：hifloat8, float8_e5m2, float8_e4m3fn, float8_e8m0
- 布尔类型：bool

**paddings 支持的数据类型**：
- int32
- int64

#### 语义说明

1. **paddings 参数**
   - shape: [N, 2]，其中 N 为输入 x 的 rank
   - paddings[i][0]: 在第 i 维前面填充的元素个数
   - paddings[i][1]: 在第 i 维后面填充的元素个数

2. **constant_values 参数**
   - 可选输入，默认值为 0
   - 用于指定填充的值
   - 必须是标量 tensor，dtype 与 x 相同

3. **mode 属性**
   - 当前仅支持 "constant" 模式
   - 未来可扩展支持 "reflect"、"edge" 等模式

4. **输出 shape 计算**
   ```
   y.shape[i] = x.shape[i] + paddings[i][0] + paddings[i][1]
   ```

#### 使用示例

```cpp
// 创建 PadV2 算子
auto pad_op = op::PadV2("pad_v2");

// 设置输入
pad_op.set_input_x(input_tensor);
pad_op.set_input_paddings(paddings_tensor);
pad_op.set_input_constant_values(value_tensor);

// 设置属性
pad_op.set_attr_mode("constant");

// 获取输出
auto output = pad_op.get_output_y();
```

#### 约束条件

1. paddings 的值必须为非负整数
2. constant_values 必须是标量 tensor
3. paddings 的 shape 必须为 [N, 2]，其中 N 等于 x 的 rank
4. 输出 y 的每个维度必须 >= 0

#### 兼容性

- **TensorFlow**: 兼容 TensorFlow 的 PadV2 算子
- **ONNX**: 部分兼容 ONNX 的 Pad 算子（constant 模式）

## 参考资料

- **参考文件**: `ops-math/conversion/pad_v3/op_graph/pad_v3_proto.h`
- **相关算子**: Pad, PadV3
- **框架兼容**: TensorFlow PadV2

## 注意事项

1. 本文件是图优化阶段的原型定义，不是算子实现代码
2. 实际算子实现在 `op_kernel/` 目录
3. 图优化相关的 fusion pass 在 `op_graph/fusion_pass/` 目录
4. 修改此文件需要同步更新算子实现代码
