- # 1 需求背景

  ## 1.1 需求来源

  cann训练营二期算子开发任务

  ## 1.2 背景介绍

  参考版本内置算子的TBE实现，在昇腾NPU上使用Ascend C编程语言实现相同功能的算子。完成算子设计，算子开发和算子测试任务。

  ### 1.2.1 LogicalAnd算子实现优化

  1. 参考内置算子实现，需实现相同功能，包含相同数据类型和相同数据格式，其中int64，double数据类型可暂不支持，广播操作可暂不支持。

  2. 算子性能要求持平原有TBE实现算子，当前可暂只支持在使用所有核进行计算时性能需不低于原有TBE算子95%。

  3. TBE参考实现：

     kernel实现：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/

     API路径：/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/tbe/dsl

  ### 1.2.2 LogicalAnd算子现状分析

  ```
  "logical_and method"
  
  dtype_x1 = x1.get("dtype").lower()
  dtype_x2 = x2.get("dtype").lower()
  if dtype_x1 == "bool" or dtype_x2 == "bool":
      dtype_x1 = "int8"
      dtype_x2 = "int8"
  
  check_tuple = ("int8",)
  para_check.check_dtype(dtype_x1, check_tuple, param_name="x1")
  para_check.check_dtype(dtype_x2, check_tuple, param_name="x2")
  
  ins = classify([x1, x2], OpPatternMode.ELEWISE_WITH_BROADCAST)
  schedules, tensors = [], []
  for (_x1, _x2) in ins:
      with tbe.compute():
          shape_x1, shape_x2 = shape_util.variable_shape([_x1, _x2])
          data_x1 = tvm.placeholder(shape_x1, name="data_x1", dtype=dtype_x1)
          data_x2 = tvm.placeholder(shape_x2, name="data_x2", dtype=dtype_x2)
          res = logical_and_compute(data_x1, data_x2, y, kernel_name)
  
          tensors.append((data_x1, data_x2, res))
          
          
  "logical_and_compute method"
  
  x1 = tbe.cast_to(x1, "float16")
  x2 = tbe.cast_to(x2, "float16")
  
  data_x = tbe.broadcast(x1, shape_max)
  data_y = tbe.broadcast(x2, shape_max)
  
  res = tbe.vmul(data_x, data_y)
  
  res = tbe.cast_to(res, "int8", True)
  ```

  通过对LogicalAnd算子TBE版本的功能分析，当前支撑的能力如下：

  1. input支持ND格式tensor，支持int8, float16, float32和bool类型输入,输入先检测数据类型，如果有一个输入为bool类型则所有输入转换为int8类型， 实际计算逻辑与运算时先转为float16完成计算再转回int8型数据。
  2. output支持ND格式tensor，支持int8, float16, float32类型输出。

  LogicalAnd算子TBE版本的整体流程如下图所示

![tbe算子整体实现流程.png](https://raw.gitcode.com/user-images/assets/8373045/372ccb5a-841f-431f-bef1-2f9f35a71989/tbe算子整体实现流程.png 'tbe算子整体实现流程.png')

  # 2 需求分析

  ## 2.1 外部组件依赖

  不涉及外部组件依赖。

  ## 2.2 内部适配模块

  适配Aclnn接口和图模式调用。

  ## 2.3 需求模块设计

  ### 2.3.1 算子原型

  1. 原型设计

     | 名称   | 类别 | dtype                           | format | shape  | 介绍 |
     | ------ | ---- | ------------------------------- | ------ | ------ | ---- |
     | Input1 | 输入 | int8,bfloat16, float16, float32 | ND     | all    | 输入 |
     | Input2 | 输入 | int8,bfloat16, float16, float32 | ND     | all    | 输入 |
     | Output | 输出 | int8,bfloat16, float16, float32 | ND     | 同输入 | 输出 |

  2. 相关约束

     Atlas A2 训练系列产品/Atlas 800I A2推理产品int8, bfloat16, float16, float32。

  # 3 需求详细设计

  ## 3.1 使能方式

  aclnn直调

  ## 3.2 需求总体设计

  ### 3.2.1 host侧设计

  当前算子暂不设计广播功能，算子计算过程不涉及数据的维度信息，故在host侧将数据视为一维向量，仅考虑数据个数，不考虑数据维度信息。

  任务均分：coreNum 根据输入长度和块大小动态调整，确保每个核心处理的数据块数均匀。

  批量搬运：tileBlockNum 和 tileDataNum 计算单次搬运的数据量，通过 finalSmallTileNum 和 finalBigTileNum 确定小核/大核的搬运次数，将多次搬运合并为批量操作，减少冗余开销。尾块的处理逻辑确保不完整块也能被合并到计算流程中，避免数据碎片。

  1. 分核策略

     优先使用满核的原则。

     如果核间能均分，可视作无大小核区分，大核小核数据块一致；

     如果核间不能均分，需要将余出的数据块分配到前几个核上。

     输入数据大小计算：通过GetInputShape和GetDataTypeLength函数获取输入数据的大小和类型长度，计算出输入数据的总字节数。

     UB内存大小和核心数量获取：通过平台信息获取UB内存大小和核心数量，并根据这些信息调整核心数量。

  2. 数据分块和内存优化策略

     充分使用UB空间的原则。

     需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。

     UB内存大小获取：通过GetCoreMemSize函数获取UB内存的大小，用于后续的数据切分计算。

     Tile块计算：根据UB内存大小和预定义的BLOCK_SIZE及BUFFER_NUM，计算出每个Tile块的数据数量。

     数据切分：将输入数据按照计算出的Tile块大小进行切分，计算出每个core需要处理的数据块数量和最后一个block的剩余数据量。

     设置切分参数：将计算出的切分参数（如每个core的数据量、Tile块大小等）设置到LogicalAndTilingData对象中。

     这些策略确保了数据在多个核心之间的均匀分布，并且在单个核心内进行了合理的切分，以提高并行处理的效率。

  3. tilingkey规划策略

     不涉及

  ### 3.2.2 kernel侧设计

  进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

  1. 由于支持Ascend C开发的硬件中AscendC::LogicalAnd支持float16、float32数据的输入，可以直接将bfloat16的数据都转成float32进行计算，其余数据类型保持原类型计算。

  2. Ascend C的LogicalAnd算子流程见下图。
  
![kernel侧实现.png](https://raw.gitcode.com/user-images/assets/8373045/e0293159-71cb-4a81-a924-e5cc4d2c03b5/kernel侧实现.png 'kernel侧实现.png')
     

  

  # 4 特性交叉分析

  # 5 可维可测分析

  ## 5.1 精度标准/性能标准

  | **验收标准** | **描述(不涉及说明原因)** | **标准来源** |
  | ------------ | ------------------------ | ------------ |
  | 精度标准     | 不低于TBE版本            |              |
  | 性能标准     | 不低于TBE版本            |              |

  ## 5.2 兼容性分析

  新算子，不涉及兼容性分析

  