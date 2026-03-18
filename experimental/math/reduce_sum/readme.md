# 需求背景

## 需求来源

基于ReduceSum算子历史TBE版本，使用Ascend C编程语言进行改造与优化，以提升算子在昇腾芯片上的执行效率和泛化能力。

ReduceSum算子实现路径为：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl

ReduceSum算子实现中的API路径：/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/tbe/dsl

## **TBE源码分析**

通过对ReduceSum算子TBE版本的源码（reduce_sum_compute 与 reduce_sum）进行分析，当前支持的能力与核心逻辑如下：

1. **支持的数据类型**：输入 x 支持 bfloat16、float16、float32、int32、int64 五种数据类型；输入 axes 支持 int32、int64 类型。  
2. **支持的属性**：支持 keep_dims 属性（布尔类型），用于控制是否保留长度为1的规约维度。  
3. **高精度求和逻辑**：为防止累加过程中的精度溢出，在非Ascend310芯片上，若输入数据类型为 float16，且硬件支持 float32 的 sum 计算，则在计算前将输入强转为 float32 进行规约求和，计算完成后再将结果 cast 回 float16。

ReduceSum算子TBE实现整体流程图如下：
![image.png](https://raw.gitcode.com/user-images/assets/8104934/cbe9471c-a165-407f-8e42-42f354833108/image.png 'image.png')
# 需求分析
## 外部组件依赖

不涉及外部组件依赖。
## 内部适配模块

适配Aclnn接口调用。
## 需求模块设计
### **算子原型**
由于任务书要求无需实现int64类型，因此对TBE中支持的int64类型不进行实现
| 名称 | 类别 | dtype | format | shape | 介绍 |
| ---- | ---- | ---- | ---- | ---- | ---- |
| x | 输入 | fp16/fp32/bf16/int32 | ND | all | 需要进行ReduceSum的输入Tensor |
| axes | 输入 | int32/int64 | 1D | all | 指定进行求和规约的轴 |
| y | 输出 | fp16/fp32/bf16/int32 | ND | all | 规约求和后的输出Tensor |

## **算子支持型号**

Atlas A2 训练系列产品 / Atlas 800I A2推理产品

# 需求详细设计
 	 
 ## 使能方式
 	 
 	 
| **上层框架**     | **涉及的框架勾选** |
| ------------ | ----------- |
| TF训练/推理      |             |
| Pytorch训练/推理 |             |
| ATC推理        | √           |
| Aclnn直调      | √           |
| OPAT调优       |             |
| SGAT子图切分     |             |
 	 
# 需求总体设计

### **host侧设计方案**

ReduceSum涉及维度的消除，因此在host侧需要根据 axes 的取值对计算进行分类（包含全量Reduce、连续尾轴Reduce、非连续轴Reduce），并据此规划数据切分策略。

**任务均分策略**：根据非Reduce维度的元素个数来计算总任务量，进而动态调整 coreNum，确保参与计算的核心能够均匀分配到数据块。

#### **1) 分核策略**

优先使用满核的原则。

* 如果核间能均分外层循环的维度，可视作无大小核区分，各核搬运的数据块一致。  
* 如果核间不能均分，需要将余出的数据块（Tail）分配到前几个核心上，确保大核比小核多处理一个单位的数据块。  
* 维度识别逻辑：在GetTiling方案中，基于输入shape和axes计算出外轴（Outer）、规约轴（Reduce）、内轴（Inner）的元素个数，计算出所需切分的总字节数。

#### **2) 数据分块和内存优化策略**

充分使用UB空间的原则。

* **UB内存大小获取**：通过获取平台UB内存的大小，结合计算逻辑中所需的临时Buffer（如fp16到fp32的类型转换Buffer），合理划分Local Memory。  
* **Tile块计算**：基于 BLOCK\_SIZE 和双缓冲（Double Buffer）机制，计算单次可搬运进UB的最大外轴或内轴数据量。  
* **数据切分**：针对连续尾轴Reduce的场景，将输入数据按照非Reduce维度的切分块大小进行分割。针对全局Reduce场景，单核内部循环加载数据块进行累加。  
* **设置切分参数**：将计算出的切分参数（如外轴切分量、内轴切分量、是否开启高精度转换标志等）设置到 ReduceSumTilingData 对象中。

#### **3) tilingkey规划策略**

利用 tilingKey 区分不同的计算场景，使得Ascend C Kernel侧能够调用最合适的API执行。

根据TBE中的实现特性，规划以下Tiling Key：

* **Key 1**：全量规约（All Reduce），对所有数据进行求和。  
* **Key 2**：尾轴连续规约（Inner Reduce），axes 指向最后一维或连续的最后几维。  
* **Key 3**：非连续轴规约（Outer/Spatial Reduce），需要进行步长跨度较大的求和计算。

### **kernel侧设计方案**

Kernel侧执行Init和Process两个阶段，Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

1. **初始化阶段**：读取Tiling参数，初始化Global Memory地址，并根据开启的流水线分配UB中的Queue。  
2. **精度保护机制**：根据TBE源码分析，若当前运行实例的输入为 half (float16) ，则在 Compute 阶段先将 Vector 中的 float16 数据通过 Cast API 转换为 float32，使用 ReduceSum API 进行 float32 的累加，最终再调用 Cast API 将结果转换回 float16 写回输出队列。  
3. **数据类型转化**：ReduceSum API不支持bf16和int32，和float16一样需要cast为float32类型
4. **计算阶段**：调用 Ascend C 的 ReduceSum API完成求和计算。

其流程图如下：

![image.png](https://raw.gitcode.com/user-images/assets/8104934/0e84403f-8a39-42c4-b45f-7e8d8e1e446c/image.png 'image.png')

## 支持硬件
 	 
| **支持的芯片版本**           | **涉及勾选** |
| --------------------- | -------- |
| 香橙派OrangePi AIpro     |          |
| Atlas 200I/500 A2推理产品 |          |
| Atlas 800I/T A2       | √        |

## 算子约束限制
 	 
 不支持广播。
 	 
# 特性交叉分析可维可测分析
 	 
## 精度标准/性能标准	 
 	 
| **验收标准** | **描述(不涉及说明原因)** | **标准来源** |
| ------------ | ------------------------ | ------------ |
| 精度标准     | 不低于TBE版本            |              |
| 性能标准     | 不低于TBE版本            |              |
 	 
## 兼容性分析
 	 
 新算子，不涉及兼容性分析
