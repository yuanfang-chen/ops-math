# 算子开发快速入门：基于ops-math仓库

本指南旨在帮助你快速上手基于`ops-math`算子仓的算子开发。我们将从环境搭建开始，完整走通一个算子的编译、部署、开发、调试和验证的全流程。

1. [环境安装](#环境安装)：通过使用Docker镜像快速部署环境。
   
2. [编译部署](#编译部署)：编译自定义算子包并进行安装，快速调用算子example验证。

3. [算子开发](#算子开发)：完成算子样例修改并重新编译部署，验证修改是否生效。

4. [算子调试与调优](#算子调试与调优)：介绍printf、dumptensor2种算子调试方法，以及msprof算子性能采集方法。

5. [算子验证](#算子验证)：介绍通过aclnn接口调用，完成算子基本功能验证。

## 一、环境安装

在开始算子开发前，你需要一个包含CANN及前置依赖的环境，使用Docker镜像是最高效的方式。

**前提条件**：
*  宿主机已安装Docker引擎，docker版本必须为1.11.2及以上
*  宿主机已安装驱动与固件，安装指导详见《[CANN 软件安装指南](https://www.hiascend.com/document/redirect/CannCommunityInstSoftware)》。

### 1. 下载镜像
你可以从昇腾官方镜像仓库获取所需的开发环境镜像。推荐使用`[xxxxxx](https://www.hiascend.com/xxxxxx)`基础镜像，它已预集成CANN软件包及ops-math所需要的其它依赖。

*   **登录**：需以root登录docker所在的宿主机。
*   **拉取镜像**：
    ```
    # 示例：拉取一个x86架构基于ubuntu的CANN镜像（arm架构请指定--platform=arm64）
    docker pull --platform=amd64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.3.rc2-910b-ubuntu22.04-py3.11
    ```
    镜像文件较大，下载需要一些时间。

### 2. Docker运行
拉取镜像后，需要以特定参数启动容器，以便容器内能访问宿主的昇腾设备。

```
# 假设您的NPU设备安装在/dev/davinci1上，并且您的NPU驱动程序安装在/usr/local/Ascend上：
docker run \
    --name cann_container \          # 为容器指定一个名称，便于后续管理
    --device /dev/davinci0 \         # 映射指定的NPU设备到容器内（关键：/dev/davinci0对应系统中第0张NPU卡，请根据`npu-smi info`命令输出的实际设备号调整此编号）
    --device /dev/davinci_manager \  # 映射NPU设备管理接口
    --device /dev/devmm_svm \        # 映射设备内存管理接口
    --device /dev/hisi_hdc \         # 映射主机-设备通信接口
    -v /usr/local/dcmi:/usr/local/dcmi \                    # 挂载设备容器管理接口工具和库
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \      # 挂载npu-smi工具，用于查看NPU状态
    -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \  # 挂载NPU驱动库
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \  # 挂载驱动版本信息文件
    -v /etc/ascend_install.info:/etc/ascend_install.info \  # 挂载安装信息文件
    -it \  # 以交互模式运行并分配一个伪终端
    swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.3.rc2-910b-ubuntu22.04-py3.11 \  # 使用的镜像名称和标签
    bash  # 容器启动后执行的命令（启动bash shell）
```
### 3. 检查环境
成功进入容器后，请检查CANN环境是否就绪。

*  **检查驱动和工具**：
    ```
    # 检查npu-smi工具能否识别设备
    npu-smi info
    ```
    如果命令正常执行并显示设备信息（如芯片名称、状态等），则驱动基础正常。

*  **检查CANN安装**：
    ```bash
    # 检查CANN Toolkit是否正常安装，并查看版本
    ls /usr/local/Ascend/latest/opp/version.info
    ```
环境准备妥当后，就可以着手进行实际的算子开发工作了。我们首先要走通从源代码到可运行算子的标准流程，以此验证整个算子工程是否正常工作。

## 二、编译部署

为快速上手基于`ops-math`算子仓的算子开发，需要验证“编码 -> 编译 -> 部署 -> 运行”这条核心路径是否通畅。选择仓库中已有的`add_example`算子进行操作，能够帮助你理解昇腾算子的工程结构、编译产出和部署方式。

### 1. 拉取ops-math仓库代码

在容器内，克隆ops-math算子仓的代码。
```
# 下载项目源码，以master分支为例
git clone https://gitcode.com/cann/ops-math.git
```

### 2. 指定add_example算子编译自定义算子包

以AddExample算子为例，假设开发交付件在examples目录，完整代码参见add_example目录。进入项目根目录，执行如下编译命令。
```
# bash build.sh --pkg --soc=${soc_version} [--vendor_name=${vendor_name}] [--ops=${op_list}]
# 以add_example算子编译为例
bash build.sh --pkg --soc=ascend910b --ops=add_example
```

若提示如下信息，说明编译成功：
```
Self-extractable archive "cann-ops-math-${vendor_name}_linux-${arch}.run" successfully created.
```
编译成功后，run包存放于项目根目录的build_out目录下。

### 3. 安装自定义算子包
```
./build_out/cann-ops-math-${vendor_name}_linux-${arch}.run
```
自定义算子包安装在${ASCEND_HOME_PATH}/opp/vendors路径中，${ASCEND_HOME_PATH}表示CANN软件安装目录，可提前在环境变量中配置。

### 4. 设置环境路径

将自定义算子包的路径导入环境变量。
```
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/${vendor_name}_math/op_api/lib:${LD_LIBRARY_PATH}
```

### 5.快速调用算子验证

通过项目根目录build.sh脚本，可快速调用算子，验证项目功能是否正常。

```
# bash build.sh --run_example ${op} ${mode} ${pkg_mode} [--vendor_name=${vendor_name}]
# 以AddExample算子的example执行为例
bash build.sh --run_example add_example eager cust --vendor_name=custom
```

执行算子样例后会打印执行结果，以AddExample算子为例，结果如下：

```
add_example result[0] is: 2.000000
add_example result[1] is: 2.000000
add_example result[2] is: 2.000000
add_example result[3] is: 2.000000
add_example result[4] is: 2.000000
add_example result[5] is: 2.000000
add_example result[6] is: 2.000000
add_example result[7] is: 2.000000
```
成功运行AddExample算子，意味着你已经掌握了标准流程。接下来，我们尝试修改这个算子的核函数代码，这是理解算子开发精髓、学习如何添加自定义逻辑的关键一步。

## 三、算子开发

在能运行现有算子的基础上，通过修改代码并观察变化，是学习开发最有效的方式。我们将给AddExample算子的Kernel实现添加调试信息，体验开发、编译、验证的完整闭环。

内置算子的工程目录结构如下，核心代码为`op_host`下`${op_name}_tiling.cpp`文件，以及`op_kernel`下`${op_name}.h`文件：

```
${op_name}                              # 替换为实际算子名的小写下划线形式
├── examples                            # 算子调用示例
│   ├── test_aclnn_${op_name}.cpp       # 算子aclnn调用示例
├── op_host                             # Host侧实现
│   ├── ${op_name}_def.cpp              # 算子信息库，定义算子基本信息，如名称、输入输出、数据类型等
│   ├── ${op_name}_infershape.cpp       # InferShape实现，实现算子形状推导，在运行时推导输出shape
│   **├── ${op_name}_tiling.cpp         # Tiling实现，将张量划分为多个小块，区分数据类型进行并行计算**
│   └── CMakeLists.txt                  # Host侧cmakelist文件
└── op_kernel                           # Device侧Kernel实现
│   ├── ${op_name}_tiling_key.h         # Tilingkey文件，定义Tiling策略的Key，标识不同的划分方式
│   ├── ${op_name}_tiling_data.h        # Tilingdata文件，存储Tiling策略相关的配置数据，如块大小、并行度
│   ├── ${op_name}.cpp                  # Kernel入口文件，包含主函数和调度逻辑
│   **└── ${op_name}.h                  # Kernel实现文件，定义Kernel头文件，包含函数声明、结构定义、逻辑实现**
├── tests                               # UT实现
│   ├── ut                              # tiling/kernel/aclnn UT实现
└── CMakeLists.txt                      # 算子cmakelist入口
```

### 1. 在核心kernel实现文件中增加打印：
找到AddExample算子的核心kernel实现文件[add_example.h](../../examples/add_example/op_kernel/add_example.h)，尝试在Init函数中增加打印：

```
__aicore__ inline void AddExample<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const AddExampleTilingData* tilingData)
{
    **// 在Init函数中增加打印**
    **AscendC::PRINTF("This is AddExample.\n");**
    blockLength_ = (tilingData->totalLength + AscendC::GetBlockNum() - 1) / AscendC::GetBlockNum();
    tileNum_ = tilingData->tileNum;
    tileLength_ = ((blockLength_ + tileNum_ - 1) / tileNum_ / BUFFER_NUM) ?
        ((blockLength_ + tileNum_ - 1) / tileNum_ / BUFFER_NUM) : 1;
        
    ...
}
```
保存修改后的kernel文件。

### 2.编译、安装修改后的自定义算子包：

参考[编译部署](#编译部署)章节中的第2~5步，完成自定义算子包的编译、安装，调用example进行验证。

如果执行算子样例后看到你添加的“This is AddExample.”信息，说明修改已成功生效，你已完成了第一次算子代码变更。

掌握了基本的修改和调试方法后，你可能会遇到更复杂的逻辑或性能问题。接下来我们介绍算子开发中的常用调试和调优手段。

## 四、算子调试与调优
### 1. 调试定位：
算子运行过程中，如果出现算子执行失败、精度异常等问题，可以打印各阶段信息，如Kernel中间结果，进行问题分析和定位。

以`AddExample`算子为例，常见调试方法如下：

* **printf**

  该接口支持打印Scalar类型数据，如整数、字符、布尔型等，详细介绍请参见[《Ascend C API》](https://hiascend.com/document/redirect/CannCommunityAscendCApi)中“算子调测API > printf”。
  
  ```c++
  blockLength_ = (tilingData->totalLength + AscendC::GetBlockNum() - 1) / AscendC::GetBlockNum();
  tileNum_ = tilingData->tileNum;
  tileLength_ = ((blockLength_ + tileNum_ - 1) / tileNum_ / BUFFER_NUM) ?
        ((blockLength_ + tileNum_ - 1) / tileNum_ / BUFFER_NUM) : 1;
  // 打印当前核计算Block长度
  AscendC::PRINTF("Tiling blockLength is %llu\n", blockLength_);
  ```
* **DumpTensor**

  该接口支持Dump指定Tensor的内容，同时支持打印自定义附加信息，比如当前行号等，详细介绍请参见[《Ascend C API》](https://hiascend.com/document/redirect/CannCommunityAscendCApi)中“算子调测API > DumpTensor”。
  
  ```c++
  AscendC::LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
  // 打印zLocal Tensor信息
  DumpTensor(zLocal, 0, 128);
  ```
### 2. 性能调优：

算子运行过程中，如果出现执行性能较差问题，可通过[msProf](https://www.hiascend.com/document/redirect/CannCommunityToolMsprof)性能分析工具分析算子各运行阶段指标数据（如吞吐率、内存占用、耗时等），从而确定问题根源，并针对性地优化。

本章以`AddExample`自定义算子为例，通过采集算子上板运行时各项流水指标分析算子Bound场景。

* **生成可执行文件**：
    ```
    bash build.sh --run_example add_example eager cust --vendor_name=custom
    ```

    调用`AddExample`的example样例，生成算子可执行文件（test_aclnn_add_example），所在目录为本项目`examples/add_example/examples/build/bin/`。

* **采集性能数据**：

进入`AddExample`算子可执行文件目录`examples/add_example/examples/build/bin/`，执行如下命令：

```bash
msprof op ./test_aclnn_add_example
```
采集结果在本项目`examples/add_example/examples/build/bin/OPPROF_*`目录，采集完成后打印如下信息：

``` text
Op Name: AddExample_a1532827238e1555db7b997c7bce2928_high_performance_1
Op Type: vector             
Task Duration(us): 97.861954 
Block Dim: 8
Mix Block Dim:
Device Id: 0
Pid: 2776181
Current Freq: 1800
Rated Freq: 1800
```
其中Task Duration是当前算子Kernel耗时，Block Dim是当前算子执行核数。

算子各项流水详细指标可关注`OPPROF_*`下`ArithmeticUtilization`文件，包含了当前各项流水的占比，具体介绍参见[msProf](https://www.hiascend.com/document/redirect/CannCommunityToolMsprof)中”性能数据文件 > msprof op > ArithmeticUtilization（cube及vector类型指令耗时和占比）“章节。


## 五、算子验证

开发好的算子完成编译部署后，可通过修改example中的输入验证功能。

- **修改输入、输出数据**：
修改输入、输出的shape信息，以及初始化数据，构造相应的输入、输出tensor。
```c++
int main()
{
    ...
    // 2. 构造输入与输出，需要根据API的接口自定义构造
    aclTensor* selfX = nullptr;
    void* selfXDeviceAddr = nullptr;
    std::vector<int64_t> selfXShape = {32, 4, 4, 4};
    std::vector<float> selfXHostData(2048, 1);
    ret = CreateAclTensor(selfXHostData, selfXShape, &selfXDeviceAddr, aclDataType::ACL_FLOAT, &selfX);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* selfY = nullptr;
    void* selfYDeviceAddr = nullptr;
    std::vector<int64_t> selfYShape = {32, 4, 4, 4};
    std::vector<float> selfYHostData(2048, 1);
    ret = CreateAclTensor(selfYHostData, selfYShape, &selfYDeviceAddr, aclDataType::ACL_FLOAT, &selfY);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* out = nullptr;
    void* outDeviceAddr = nullptr;
    std::vector<int64_t> outShape = {32, 4, 4, 4};
    std::vector<float> outHostData(2048, 1);
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
}
```
- **执行算子用例、打印输出结果**：
```
    bash build.sh --run_example add_example eager cust --vendor_name=custom
```
执行算子样例后会打印输出结果。

## 总结
通过从环境搭建、编译部署AddExample自定义算子包，到修改代码、调试调优，直至完成端到端验证的完整流程，你已初步掌握了基于ops-math仓库算子开发的核心环节。

以上介绍的为快速入门算子开发的最简路径，若需进一步了解各环节内容，请参考：

- [环境部署](../context/quick_install.md)：介绍项目基础环境的搭建，包括软件包和第三方依赖的获取和安装。
- [编译部署及算子调用](docs/invocation/quick_op_invocation.md)：环境部署后，介绍如何快速编译算子包并实现算子调用。
- [算子开发](../docs/develop/aicore_develop_guide.md)：环境部署后，介绍如何快速开发算子，包括创建算子工程、实现Tiling和Kernel核心交付件等。
- [调试调优](docs/debug/op_debug_prof.md)：介绍常见的算子调试和调优方法，如DumpTensor、msProf等。

