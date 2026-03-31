# PadV3算子需求分析与设计说明书

# 1. 需求分析【SE】

## 1.1 需求背景

## 1.2 基准分析

## 1.3 竞品分析## 【SE】

### 1.3.1 接口实现分析

#### 1.3.1.1 Tensorflow

##### 1.3.1.1.1 接口

```
tf.pad(
    tensor, paddings, mode='CONSTANT', constant_values=0, name=None
)
```

##### 1.3.1.1.2 接口约束

**针对REFLEECT和SYMMETRIC模式，paddings大小有特殊约束：**

If `mode` is "REFLECT" then both `paddings[D, 0]` and `paddings[D, 1]` must be no greater than `tensor.dim_size(D) - 1`. If `mode` is "SYMMETRIC" then both `paddings[D, 0]` and `paddings[D, 1]` must be no greater than `tensor.dim_size(D)`

##### 1.3.1.1.3 调用示例

```
t = tf.constant([[1, 2, 3], [4, 5, 6]])
paddings = tf.constant([[1, 1,], [2, 2]])
# 'constant_values' is 0.
# rank of 't' is 2.
tf.pad(t, paddings, "CONSTANT")  # [[0, 0, 0, 0, 0, 0, 0],
                                 #  [0, 0, 1, 2, 3, 0, 0],
                                 #  [0, 0, 4, 5, 6, 0, 0],
                                 #  [0, 0, 0, 0, 0, 0, 0]]

tf.pad(t, paddings, "REFLECT")  # [[6, 5, 4, 5, 6, 5, 4],
                                #  [3, 2, 1, 2, 3, 2, 1],
                                #  [6, 5, 4, 5, 6, 5, 4],
                                #  [3, 2, 1, 2, 3, 2, 1]]

tf.pad(t, paddings, "SYMMETRIC")  # [[2, 1, 1, 2, 3, 3, 2],
                                  #  [2, 1, 1, 2, 3, 3, 2],
                                  #  [5, 4, 4, 5, 6, 6, 5],
                                  #  [5, 4, 4, 5, 6, 6, 5]]
```

**空tensor:**
reflect不支持，会报错；symmetric返回空tensor:

```
>>> empty_tensor = tf.zeros([4, 0, 3], dtype=tf.float32)
>>> paddings = [[1, 1], [0, 0], [1, 1]]
>>> tf.pad(empty_tensor, paddings, mode='reflect')
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
  File "/usr/local/lib/python3.8/site-packages/tensorflow/python/util/traceback_utils.py", line 153, in error_handler
    raise e.with_traceback(filtered_tb) from None
  File "/usr/local/lib/python3.8/site-packages/tensorflow/python/eager/execute.py", line 53, in quick_execute
    tensors = pywrap_tfe.TFE_Py_Execute(ctx._handle, device_name, op_name,
tensorflow.python.framework.errors_impl.InvalidArgumentError: {{function_node __wrapped__MirrorPad_device_/job:localhost/replica:0/task:0/device:CPU:0}} paddings must be less than the dimension size: 0, 0 not less than 0 [Op:MirrorPad]

```

```
>>> empty_tensor = tf.zeros([4, 0, 3], dtype=tf.float32)
>>> paddings = [[1, 1], [0, 0], [2, 1]]
>>> tf.pad(empty_tensor, paddings, mode='symmetric')
<tf.Tensor: shape=(6, 0, 6), dtype=float32, numpy=array([], shape=(6, 0, 6), dtype=float32)>

```

#### 1.3.1.2 Torch

##### 1.3.1.2.1 接口

```
torch.nn.functional.pad(input, pad, mode='constant', value=None)
```

##### 1.3.1.2.2 接口约束

Parameters**:*** **input** ([*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor "torch.Tensor")) – N-dimensional tensor

* **pad** ([*tuple*](https://docs.python.org/3/library/stdtypes.html#tuple "(in Python v3.14)")) – m-elements tuple, where m2≤**2**m**​**≤ input dimensions and m**m** is even.
* **mode** ([*str*](https://docs.python.org/3/library/stdtypes.html#str "(in Python v3.14)")) – `<span class="pre">'constant'</span>`, `<span class="pre">'reflect'</span>`, `<span class="pre">'replicate'</span>` or `<span class="pre">'circular'</span>`. Default: `<span class="pre">'constant'</span>`
* **value** ([*float*](https://docs.python.org/3/library/functions.html#float "(in Python v3.14)") *|* ​*None*​) – fill value for `<span class="pre">'constant'</span>` padding. Default: `<span class="pre">0</span>`

针对'reflect'、'circular'模式:
1D要求输入的维度为[2D, 3D]
2D要求输入的维度为[3D, 4D]
3D要求输入的维度为[4D, 5D]

##### 1.3.1.2.3 调用示例

```
t4d = torch.empty(3, 3, 4, 2)
p1d = (1, 1) # pad last dim by 1 on each side
out = F.pad(t4d, p1d, "constant", 0)  # effectively zero padding
print(out.size())
p2d = (1, 1, 2, 2) # pad last dim by (1, 1) and 2nd to last by (2, 2)
out = F.pad(t4d, p2d, "constant", 0)
print(out.size())
t4d = torch.empty(3, 3, 4, 2)
p3d = (0, 1, 2, 1, 3, 3) # pad by (0, 1), (2, 1), and (3, 3)
out = F.pad(t4d, p3d, "constant", 0)
print(out.size())
```

```
>>> x=torch.arange(8,dtype=torch.float32).reshape(2,2,2)
>>> paddings = [2,2,1,1]
>>> F.pad(x, paddings, mode='replicate')
tensor([[[0., 0., 0., 1., 1., 1.],
         [0., 0., 0., 1., 1., 1.],
         [2., 2., 2., 3., 3., 3.],
         [2., 2., 2., 3., 3., 3.]],

        [[4., 4., 4., 5., 5., 5.],
         [4., 4., 4., 5., 5., 5.],
         [6., 6., 6., 7., 7., 7.],
         [6., 6., 6., 7., 7., 7.]]])

```

**空tensor:**

```
>>> x=torch.rand((0,3,4),dtype=torch.float32)
>>> m = nn.ReplicationPad2d((1,1))
>>> m(x)
tensor([], size=(0, 3, 6))
>>> x=torch.rand((3,0,4),dtype=torch.float32)
>>> m(x)
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
  File "/usr/local/lib/python3.8/site-packages/torch/nn/modules/module.py", line 1518, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
  File "/usr/local/lib/python3.8/site-packages/torch/nn/modules/module.py", line 1527, in _call_impl
    return forward_call(*args, **kwargs)
  File "/usr/local/lib/python3.8/site-packages/torch/nn/modules/padding.py", line 515, in forward
    return F.pad(input, self.padding, 'replicate')
RuntimeError: Expected 2D or 3D (batch mode) tensor with possibly 0 batch size and other non-zero dimensions for input, but got: [3, 0, 4]


```

### 1.3.2 性能验证

### 1.3.3 优劣势

## 1.4 客户需求分析

### 1.4.1 扫网需求

### 1.4.2 TOP客户需求（SA/AE/PO）

##### 1.4.2.1.4 运行环境

> 示例如下:

| 类型     | 描述                                                         |
| -------- | ------------------------------------------------------------ |
| 芯片信息 | Ascend 910D                                                  |

##### 1.4.2.1.5 性能要求

**symmetric/reflect/edge模式在paddings>=4时，只交付功能，不交付性能。**

##### 1.4.2.1.6 交付方式

##### 1.4.2.1.6 参考信息

## 1.5 需求分析总结## 【SE(新算子) MDE(旧算子)】

### 1.5.1 运行环境

Ascend 910D

### 1.5.2 调用方式

单算子模式（即aclnn）

### 1.5.3 交付方式

> **<font color="Blue">交付方式是二进制或者源码，分批交付时要明确交付内容。</font>**

**交付方式**：算子包（含二进制）

**交付时间**：
1030：交付constant模式（padV3的constant模式）

其中：
(1) padding如果有正有负，暂时网络中未遇到，且1971不支持，因此当前只补齐功能，后续网络中遇到时再优化。使用SIMT实现。
(2) padding全负，类似slice功能。可以直接走slice，可以保证功能和性能（性能与slice持平）

### 1.5.4 交付件

> 描述包含的交付件有哪些

| 序号|交付件 | 是否需要|涉及变动 |备注|
| -------| ------------ | -------- |---|---|
|01|OpDef定义（信息库）|是|否|必选，手写|
|02|算子kernel实现|是|是|必选，手写|
|03|算子tiling函数|是|是|必选，手写|
|04|ACLNN直调|是|否|必选，有条件自动生成|
|05|Torch API适配 - 单算子|是|否|必选，手写|
|06|算子二进制配置|是|否|必选，有条件自动生成|
|07|自定义二进制查找key|否|否|必选，有条件自动生成|
|08|二进制知识库查找/解析|否|否|可选，手写|
|09|算子原型|是|是|必选，有条件自动生成|
|10|算子infershape|是|否|必选，有条件自动生成|
|11|算子inferdatatype|是|否|必选，有条件自动生成|
|12|TensorFlow插件|是|否|必选，手写|
|13|Onnx插件|是|否|必选，手写|
|14|Torch插件 - 图|是|否|必选，手写|
|15|算子infer axis type|否|否|必选，手写|
|16|算子infer format|否|否|可选，手写|
|17|ACLNN FALLBACK|否|否|可选，有条件自动生成|
|18|op_select_format|否|否|可选，手写|
|19|check_support|否|否|可选，手写|
|20|get_op_specific_info|否|否|可选，手写|
|21|Caffe插件|否|否|可选，手写|
|22|TF Scope融合PASS插件|否|否|可选，手写|
|23|图融合pass|否|否|可选，手写|
|24| ACLNN API头文件发布配置   | 是|否 |必选，手写|



### 1.5.8 图模式IR

```cpp
/**
* @brief Pads a tensor.
* @par Inputs:
* Three inputs, including:
* @li x: A Tensor. Must be one of the following types: float16, bfloat16(only support on constant mode),
* float32, double, int32, uint8, int16, int8, complex64, int64,
* qint8, quint8, qint32, qint16, quint16, uint16, complex128, uint32, uint64, bool.
* @li paddings: A Tensor of type int32 or int64.
* @li constant_values: A optional Tensor, dtype same as "x"
* @par Attributes:
* @li mode: An optional string, Defaults to "constant", indicates paddings mode, support "constant", "reflect", "edge"
* @li paddings_contiguous: An optional bool value, Defaults to true.
* If true, paddings is arranged as [[begin0, end0], [begin1, end1], ...]
* If false, paddings is arranged as [[begin0, begin1], ..., [end0, end1], ...]
* @par Outputs:
* y: A Tensor of the same type as "x".
* @par Third-party framework compatibility:
* Compatible with ONNX operator Pad.
  */
  REG_OP(PadV3)
  .INPUT(x, TensorType({TensorType::BasicType(), DT_BOOL}))
  .INPUT(paddings, TensorType::IndexNumberType())
  .OPTIONAL_INPUT(constant_values, TensorType::BasicType())
  .OUTPUT(y, TensorType({TensorType::BasicType(), DT_BOOL}))
  .ATTR(mode, String, "constant")
  .ATTR(paddings_contiguous, Bool, true)
  .OP_END_FACTORY_REG(PadV3)

```

## 2.2 图模式实现设计## 【SE(新算子) MDE(旧算子)】

### 2.2.1 插件设计

### 2.2.2 融合规则设计

### 2.2.3 切分规则设计

### 2.2.4 信息库设计

> <font color="blue">对应平台支持的数据类型，是否需要设置值依赖</font>

```cpp
static const std::vector<ge::Format> format = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
};
static const std::vector<ge::DataType> valueDataType = {
    ge::DT_INT8,    ge::DT_UINT8, ge::DT_INT16,   ge::DT_UINT16,  ge::DT_INT32,   ge::DT_UINT32,  ge::DT_INT64,
    ge::DT_UINT64,  ge::DT_BF16,  ge::DT_FLOAT16, ge::DT_FLOAT,   ge::DT_DOUBLE,  ge::DT_BOOL,
    ge::DT_INT8,    ge::DT_UINT8, ge::DT_INT16,   ge::DT_UINT16,  ge::DT_INT32,   ge::DT_UINT32,  ge::DT_INT64,
    ge::DT_UINT64,  ge::DT_BF16,  ge::DT_FLOAT16, ge::DT_FLOAT,   ge::DT_DOUBLE,  ge::DT_BOOL
};

static const std::vector<ge::DataType> padDataType = {
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32
};

class PadV3 : public OpDef {
 public:
  explicit PadV3(const char* name) : OpDef(name) {
    this->Input("x").ParamType(REQUIRED).DataType(valueDataType).Format(format).UnknownShapeFormat(format);
    this->Input("paddings")
        .ParamType(REQUIRED)
        .ValueDepend(OPTIONAL)
        .DataType(padDataType)
        .Format(format)
        .UnknownShapeFormat(format);
    this->Input("constant_values").ParamType(OPTIONAL).ValueDepend(OPTIONAL).DataType(valueDataType).Format(format)
        .UnknownShapeFormat(format);
    this->Output("y").ParamType(REQUIRED).DataType(valueDataType).Format(format).UnknownShapeFormat(format);
    this->Attr("mode").AttrType(OPTIONAL).String("constant");
    this->Attr("paddings_contiguous").AttrType(OPTIONAL).Bool(true);

    OpAICoreConfig aicore_config;
    aicore_config.DynamicCompileStaticFlag(true)
        .DynamicFormatFlag(false)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .NeedCheckSupportFlag(false)
        .PrecisionReduceFlag(true)
        .ExtendCfgInfo("opFile.value", "pad_v3_apt");
    this->AICore().AddConfig("ascend910_95", aicore_config);
    this->AICore().AddConfig("mc62cm12a", aicore_config);
  }
};

OP_ADD(PadV3);
```

## 2.3 Torch NPU API 与 AtenIR设计## 【SE(新算子) MDE(旧算子)】

## 2.4 Constant Kernel实现设计## ## 【SE&MDE 基于模板，SE给性能指标】

### 2.4.1 总体规格设计【SE】

#### 2.4.2.1 模板划分

针对Constant的Pad模式，按照整体规划5个模板：

1. Padding数值全为负数时，调用Slice算子的Tiling和Kernel，tilingKey为1xxxx:

分别对应slice算子的各个tilingkey:

```cpp
#define PAD_SLICE_KEY_MOVE_ALIGN 10100
#define PAD_SLICE_KEY_MOVE_ALIGN_LAST_DIM 10101
#define PAD_SLICE_KEY_NDDMA 10102
#define PAD_SLICE_KEY_NDDMA_LAST_DIM 10103
#define PAD_SLICE_KEY_MOVE_ALIGN_TWO_DIM 10150
#define PAD_SLICE_KEY_SIMT 10200
#define PAD_SLICE_KEY_MOVE_ALIGN_GATHER 10300
#define PAD_SLICE_KEY_MOVE_UNALIGN_GATHER 10301
#define PAD_SLICE_KEY_TWO_DIM_SMALL_SHAPE 10400
```

2. Padding数值部分为负，部分为正时，或者shape乘积小于4096,或者UB切-4既以上时，使用SIMT模板，TilingKey：20000

```cpp
#define CONSTANT_SIMT_BRANCH 20000
```

3. Padding数值全为正数时，如果UB切分到-1轴，TilingKey：30010

```cpp
#define CONSTANT_CUT_LAST_DIM_BRANCH 30010
```

4. Padding数值全为正数时，如果输出W大于128B，TilingKey：300x1
   其中x为2、3、4，分别表示ub切在-2、-3、-4轴上，kernel中可将tilingkey作为模板参数使用，从中取出x的值，代码中可使用constexpr判断，减少单kernel编译后的大小。

```cpp
#define CONSTANT_BIG_LAST_DIM_BRANCH_DIM2 30021
#define CONSTANT_BIG_LAST_DIM_BRANCH_DIM3 30031
#define CONSTANT_BIG_LAST_DIM_BRANCH_DIM4 30041
```

5. Padding数值全为正数时，如果输出W小于等于128B，TilingKey：300x2
   其中x为2、3、4，分别表示ub切在-2、-3、-4轴上。

```cpp
#define CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM2 30022
#define CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM3 30032
#define CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM4 30042
```

#### 2.4.2.2 代码结构

```
ops-math\conversion\pad_v3
├── docs/
│   └── aclnnConstantPadNd.md     # aclnn说明文档
├── examples/
│   └── test_aclnn_constant_pad_nd.cpp # aclnn接口调用样例
├── op_api/
│   └── aclnn_constant_pad_nd.cpp     # aclnn L2接口
│   └── aclnn_constant_pad_nd.h     # aclnn L2接口
│   └── pad_v3.cpp     # aclnn L0接口
│   └── pad_v3.h     # aclnn L0接口
├── op_graph/
│   └── pad_v3_proto.h     # 算子原型
├── op_host/
│   └── pad_v3_def.cpp     # 算子信息库
│   └── pad_v3_infershape.cpp     # 算子信息库
│   └── arch35
│          └── pad_v3_tiling_arch35.cpp    # tiling代码
│          └── pad_v3_tiling_arch35.h       # tiling代码
├── op_kernel/
│   └── pad_v3_apt.cpp     # kernel入口
│   └── arch35
│       └── pad_cut_last_dim.h      # ub切尾轴的kernel代码
│       └── pad_big_last_dim.h      # 尾轴较大的kernel代码
│       └── pad_small_last_dim.h      # 尾轴较小的kernel代码
│       └── pad_simt.h      # simt模板的kernel代码
│       └── pad_v3_tilingdata.h # 定义tilingdata的结构体
├── tests/
│   └── ut
│       └── op_api
│           └── test_aclnn_constant_pad_nd.cpp
│       └── op_host
│           └── test_pad_v3_infershape.cpp
│           └── arch35
│                └── test_pad_v3_tiling_arch35.cpp

```

### 2.4.2 Tiling策略

#### 2.4.2.1 Tiling侧公共处理

1. 获取输入、attr的值。
2. 参数校验：
   （1）输入shape维度校验(不超过8维)
   （2）判断padding个数是否为输入shape的2倍。
   （3）依据属性`paddings_contiguous`，判断padding数值是否合法（inshape + pad后，不能为负数）：
    paddings_contiguous解释如下， 假设 padding在内存连续存储为 [0, 1, 2, 3, 4, 5, 6, 7]，则：
    paddings_contiguous=true，表示输入的第0/1/2/3维左右pad分别为 [[0, 1], [2, 3], [4, 5], [6, 7]] (左右左右左右)
3. 判断padding的数值，用isPadAllPositive和isPadAllNegative, 分别表示Padding为全正、全负，用于模板的区分。
4. 合轴。当某根轴的padding全为0时，可以与高维合并，注意padding个数需要做相应的更正。特殊的，如果输入为空tensor，则输入可以合为一根轴，shape为(0,); 输出shape为pad后的大小（outShapeSize,）.
    举例：
    原始输入为：
    input.shape=(C,H,W), pad={[1,2],[0,0],[2,2]}
    output.shape=(C+3,H, W+4)
    合轴后变为：
    input.shape=(C\*H,W), pad={[H,2H],[2,2]}
    output.shape=(C\*H+3H, W+4)
    两者是等价的。
    伪码如下：

```cpp
// 要求各子函数都是返回ge::graphStatus类型的值，如果失败，返回ge::GRAPH_FAILED
ge::graphStatus PadACTiling::DoTiling()
{
    Init(); // 获取 vector核数、ub大小、block大小、GetVRegSize
    GetShapeAttrsInfo(); // 获取输入x的shape和dtype，以及算子的attr值。并根据 paddings_contiguous 规则，将padding归一化为第0维到第n维的左右pad: [left0, right0], [left1, right1], [left2, right2] ...
    CheckPaddings(); //校验padding后维度不能为负数，以及获取isPadAllPositive和isPadAllNegative的值
    DimensionCollapse(); // 合轴，空tensor时，可以合为一根轴;inshape为0，outshape为pad后的大小
    // tiling切分
    if (mode == 'constant') {
        DoTilingModeConstant();
    }
}
```

#### 2.4.2.2 Tilingdata

使用标准c++ 语法定义tilingdata，参考[https://www.hiascend.com/document/detail/zh/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_00024.html](https://)

PadV3算子的tilingdata定义为 pad_v3_tilingdata.h：

```cpp
constexpr uint64_t PAD_MAX_DIMS_NUM = 8;
struct PadACTilingData {
    uint8_t dimNum; // 合轴后的维度大小
    uint8_t ubAxis; // ub切分轴的下标，从0 开始
    uint32_t ubFactor; // ub切分轴的切分因子
    uint32_t ubTotalCount; // ub切分轴切分后剩余的大小，与高维的乘积
    uint32_t ubPerCoreCount; // ceildiv(ubTotalCount, usedCorenum)
    uint32_t outTileSize; // ub切分块的大小
    uint32_t additionTileSize; // 需要的额外ub空间大小
    uint64_t inShape[PAD_MAX_DIMS_NUM]; // 合轴后的input shape大小
    uint64_t outShape[PAD_MAX_DIMS_NUM]; // 合轴后的output shape大小
    uint64_t inStride[PAD_MAX_DIMS_NUM]; // 合轴后的input shape对应的stride大小
    uint64_t outStride[PAD_MAX_DIMS_NUM]; // 合轴后的output shape对应的stride大小
    int64_t leftPad[PAD_MAX_DIMS_NUM]; // 合轴后的每一维度上的leftPad大小
};
```

#### 2.4.2.3 tiling方案

DoTilingModeConstant() 整体切分如下：

```
if (isPadAllPositive_ && outShapeSize >= 4096) {
    DoTilingWithConstant();
} else if (isPadAllNegative_) {
    // 调用Slice的Tiling
    // 1. 构造符合slice tiling的输入
    ......
    // 2. 调用 SliceTilingForAscendC
    SliceTilingForAscendC();
    // 3. 修改slice的TilingKey，以符合pad tilingkey的规范
    tilingKey_ = 10000 +  context_->GetTilingKey();
} else {
    // simt模板
    tilingKey_ = 20000;
}
```

当 isPadAllPositive_=true，需要走性能优化模板。注意，constant场景的切分策略都是针对output shape做切分。并且优先用满ub，剩下的量再开多核。

每个模板的ub占用大小，参考kernel详细设计章节。
整体伪码如下， DoTilingWithConstant()：

```cpp
// 步骤一：优先尝试选择切尾轴（本文认为W轴为尾轴）的模板:
additionTileSize_ = vectorSize_; // ub切尾轴的额外空间，vectorSize为256B
availbleUbSize = min(ubSize / 2 - additionTileSize_, 64KB)
if (尾轴 * 2 > availbleUbSize || dimNum == 1) {
    tilingKey = CONSTANT_CUT_LAST_DIM_BRANCH;
    // 计算ub切分轴及切分因子...
    return;
}

// 步骤二：尾轴大于 VL/2的模板
if (alignUp(lastDim, blockSize) > vectorSize_ / 2) {
    availbleUbSize = min(ubSize / 2 - additionTileSize_, 64KB)
    // 方式： 针对shape为  N V H C W， 从右往左，即从W轴开始，判断ub内数据不能超过 availbleUbSize，即可找到切分轴
    // 由于ub内VF操作，最多只能支持4层for循环，即ub最多切到 V 轴。
    // 找到切分轴，可计算得到 tilingdata的 outTileSize  和 ubFactor 和 ubAxis

    tilingKey = 30001 + (dimNum_ - ubAxis_) * 10; // tilingkey带上ub内有多少根轴
    return;
}

// 步骤三：尾轴小于等于 VL/2的模板
//暂时不实现

// 步骤四： 计算 ubTotalCount 和 ubPerCoreCount
// 假设ub切 NVHCW中的H轴，则 ubTotalCount = N*V*ceilDiv(H, ubFactor)
// ubPerCoreCount = ceilDiv(ubTotalCount, vectorCoreNum)
// 计算ub切分轴对应的切分份数
auto factorCount = CeilDiv(shape[ubAxis], ubFactor);
// 计算所有需要处理的ubFactor个数
auto ubTotalCount = Mul(shape[0...ubAxis-1]) * factorCount;
// 计算每个核需要处理的ubFactor个数
auto ubPerCount = CeilDiv(ubTotalCount, blockNum);

```

### 2.4.3 pad全为负数模板-设计### 【SE(主)&MDE】

#### 2.4.3.1 计算流程图

**1.  调用`SliceTilingForAscendC` 接口，构造`SliceParasRuntime2`结构体**

```
struct SliceParasRuntime2 {
    gert::Shape input;
    gert::Shape output_shape;
    ops::QuickVector begin_list;
    ops::QuickVector end_list;
    ops::QuickVector stride_list;
    int64_t tiling_mode = 0;
    int64_t core_num = 0;
};
```

**2.  为防止Pad后续TilingKey与Slice算子的TilingKey冲突，需改写Slice算子Tiling返回后的Tiling，通过context接口提供的`GetTilingKey`接口，将获取到的TilingKey前面加上10000 , 再通过`SetTilingKey`接口设置回去**

**3. Kernel侧调用Slice的Kernel时，offsets、sizes等入参传nullptr**

#### 2.4.3.2 Buffer分配

使用Slice算子的Buffer分配方式

#### 2.4.3.3 Tiling策略和数据地址偏移计算

**tilingData设计**

使用Slice算子TilingData

##### 2.4.3.3.1 核间tiling策略和数据地址偏移计算

使用Slice算子策略

##### 2.4.3.3.2 核内Tiling策略和数据地址偏移计算

使用Slice算子策略

#### 2.4.3.4 性能指标拆解

#### 2.4.3.5 精度指标拆解

二进制一致

### 2.4.4 SIMT模板-设计### 【SE(主)&MDE】

#### 2.4.4.1 计算流程图

kernel实现：
1.根据blockidx计算本核输出的output的索引outPutIdx，并转换成多维坐标；
2.根据输入输出shape、leftpad、rightpad的个数，判断outputidx是否为pad值; 如果不是pad值，需要计算出输入索引inputIndex;
3.SIMT gather行为
4.如果inputshape或outputshape占用字节数超过uint32的最大值，simt vf需要使用uint64计算坐标，因此要单独再写个simt模板，支持超大shape。参考slice。
5.为了提升性能，需要将1~8维的模板，封装成不同的simt vf函数
6.如下实现为伪码，实际代码需要参考slice的simt模板，使用快速除法计算坐标。

```cpp
// 仅举例3维场景，其他维度类似
template <typename T>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimThree(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, T fillValue, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t outShape1, uint32_t outShape2, uint32_t inShape0, uint32_t inShape1, uint32_t inShape2,
    uint32_t m1, uint32_t m2, uint32_t s1, uint32_t s2, int32_t left0, int32_t left1, int32_t left2)
{
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        // output展平后的每个点
        uint32_t yIdx = idx; 
        // 计算该点在out shape上每一维上的index索引
        uint32_t Index2 = yIdx - Simt::UintDiv(yIdx, m2, s2) * outShape2; // a % b = a - (a / b) * b
        yIdx = Simt::UintDiv(yIdx, m2, s2);
        uint32_t Index1 = yIdx - Simt::UintDiv(yIdx, m1, s1) * outShape1;
        uint32_t Index0 = Simt::UintDiv(yIdx, m1, s1);

        // 计算该点在input shape上每一维上的index索引
        int32_t inIndex2 = Index2 - left2;
        int32_t inIndex1 = Index1 - left1;
        int32_t inIndex0 = Index0 - left0;

        if (inIndex2 >= 0 && inIndex2 < inShape2 && inIndex1 >= 0 && inIndex1 < inShape1 && inIndex0 >= 0 &&
            inIndex0 < inShape0) {
            outputGM[idx] = inputGM[inIndex0 * inShape1 * inShape2 + inIndex1 * inShape2 + inIndex2];
        } else {
            outputGM[idx] = fillValue;
        }
    }
}

template <typename T>
   __aicore__ inline void PadSimt<T>::Process(GM_ADDR tiling)
{
    // 只有一维，不需要使用快速除法，直接调用VF。
    // mTD 是tilingdata的指针
    if (mDimNum == 1) {
        Simt::VF_CALL<SimtComputeDimOne<T>>(Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM.GetPhyAddr()), constValue_, mTD->outShape[0], mBlockIdx, blockNum, mTD->inShape[0], mTD->leftPad[0]);
        return;
    }

    // 快速除法
    uint32_t s[8];
    uint32_t m[8];

    for (uint32_t i = 1; i < mDimNum; ++i) {
        GetUintDivMagicAndShift(m[i], s[i], static_cast<uint32_t>(mTD->outShape[i]));
    }

    // 按维度调用不同的vf函数
    if (mDimNum == 2) {
        Simt::VF_CALL<SimtComputeDimTwo<T>>(Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM.GetPhyAddr()), constValue_, outputSize, mBlockIdx, blockNum, mTD->outShape[1], mTD->inShape[0], mTD->inShape[1], m[1], s[1], mTD->leftPad[0], mTD->leftPad[1]);
    } else if (mDimNum == 3) {
        Simt::VF_CALL<SimtComputeDimThree<T>>(Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM.GetPhyAddr()), constValue_, outputSize, mBlockIdx, blockNum, mTD->outShape[1], mTD->outShape[2], mTD->inShape[0], mTD->inShape[1], mTD->inShape[2], m[1], m[2], s[1], s[2], mTD->leftPad[0], mTD->leftPad[1], mTD->leftPad[2]);
    } else if (mDimNum == 4) {

    } else if (mDimNum == 5) {

    } // 完善6 7 8维的实现, 同上
}

```

#### 2.4.4.2 Buffer分配

不涉及

#### 2.4.4.3 Tiling策略和数据地址偏移计算

使用 2.4.2.2 章节定义的Tilingdata

##### 2.4.4.3.1 核间tiling策略和数据地址偏移计算

##### 2.4.4.3.2 核内Tiling策略和数据地址偏移计算

#### 2.4.4.4 性能指标拆解

#### 2.4.4.5 精度指标拆解

二进制一致

### 2.4.5 ub切尾轴模板-设计### 【SE(主)&MDE】

#### 2.4.5.1 计算流程

按照pad的大小和对齐情况分析：
1、本次ub处理的输出，全是pad部分，则只需要调用 Duplicate 接口，填充pad的值，然后MTE3搬出即可
2、本次ub处理的输出，包含左pad部分+真实输入：先对ub Duplicate需要填充的值
（1）、真实输入的起始位置在ub内是32B对齐的，则将真实输入拷到ub上的对应位置
（2）、真实输入的起始位置在ub内是非32B对齐的，则从左pad点往后找到32B对齐位置，记为A点，并计算偏移个数，从gm对应的偏移位置载入数据到A点，那么A点前的非对齐数据需要额外处理：预留一块临时空间，将非对齐的数据从gm搬入，然后通过寄存器的非对齐写出，可以写到ub上的非32B对齐的位置。
3、本次ub包含真实输入+右pad部分：先对ub Duplicate需要填充的值
（1）右pad点起始位置在ub内32B对齐，则不需要操作
（2）右pad点起始位置在ub内非32B对齐，那么MTE2搬入后，右pad点数据可能被污染，需要从右pad点往前找到32B对齐点，载入到寄存器，使用Copy指令的merging方式，将右pad点后面的数据dup为pad的值
4、本次ub处理的输出，包含左pad+真实输入+右pad，则同2和3的处理
5、本次ub处理的输出，只有输入，没有pad部分，则搬入后直接搬出即可


#### 2.4.5.2 Buffer分配

辅助空间：4KB， 开启double buffer，则总共占用8KB
UB大小减去辅助空间后，均分为2份（开启double buffer），如果超过64KB，则使用64KB；每份大小对齐到256B


#### 2.4.5.3 Tiling策略和数据地址偏移计算



##### 2.4.5.3.1 核间tiling策略和数据地址偏移计算


kernel侧核间偏移：

```cpp
// 每个核处理起始idx
startIdx = ubPerCount  * blockIdx;
if (startIdx >= ubTotalCnt) {
    return;
}
uint32_t endIdx = (blockIdx + 1L) * >ubPerCount;
endIdx = (endIdx < ubTotalCount ? endIdx : ubTotalCount);
// 每个核起始偏移, 循环计算每个维度的偏移, i=ubAxis, shape[i]取值为factorCount
for(auto i = ubAxis; i >=0; i--)
{
    start += startIdx % shape[i] * dstStride[i];
    idx = startIdx / shape[i];
}
可以算出每个核处理的out gm中的起始偏移地址  start
```

##### 2.4.5.3.2 核内Tiling策略和数据地址偏移计算

```cpp
// 每个循环处理起始idx
for(auto idx = startIdx; idx < Min(ubPerCount  * (blockIdx + 1), ubTotalCount); idx++) {
    // 每个循环起始偏移, 循环计算每个维度的偏移, i=ubAxis, shape[i]取值为factorCount
    for(auto i = ubAxis; i >= 0; i--)
    {
        start += idx % shape[i] * dstStride[i];
        idx = idx / shape[i];
    }
}
```

#### 2.4.4.4 性能指标拆解

#### 2.4.4.5 精度指标拆解

二进制一致

