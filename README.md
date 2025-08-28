# ops-math

## Latest News🔥

| 最新动态                                                     | 更新时间   |
| ------------------------------------------------------------ | ---------- |
| ops-math项目首次上线，目前适用`Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组/Atlas A3 训练系列产品/Atlas A3 推理系列产品`，产品形态介绍请参见[LINK](https://www.hiascend.com/document/redirect/CannCommunityProductForm)。 | 2025-09-30 |

## 概述

本项目是[CANN](https://hiascend.com/software/cann) （Compute Architecture for Neural Networks）算子库中提供数学计算能力的基础算子库，简称ops-math，涵盖常见的张量加、减、乘、除等操作。
ops-math在CANN架构中位置如下图所示：

![原理图](docs/figures/architecture.png)

算子库提供丰富且深度优化、硬件亲和的高性能算子，为AI网络在昇腾硬件上加速计算奠定基础。算子分为高阶算子、基础算子和算子框架层，自上而下，上层算子运行依赖下层算子。具体来说，高阶算子依赖基础算子，而所有算子都依赖底层框架。

算子库按功能划分为：

- ops-nn：指神经网络（Neural Network，NN）类算子仓，提供诸如Matmul等算子。
- ops-cv：指计算机视觉（Computer Vision）类算子仓，提供诸如GridSample等算子。
- ops-transformer：指transformer类大模型算子仓，提供诸如FlashAttention、MoE（Mixture of Experts）等算子。
- **ops-math（本项目）**：指数学类基础算子仓，提供诸如Add、Abs等算子。
- ops-base：指算子基础框架仓，提供基础的调度能力（如Tensor创建/释放、workspace复用等）和公共依赖项（如公共头文件、公共结构体、公共调度框架等）。

希望开发者通过学习本项目能掌握aclnn接口、图模式以及主流AI框架（如PyTorch等）调用算子的方法，深入了解算子的开发过程，能在实际业务中开发高性能算子。

## 版本配套说明

- 本项目会创建与CANN软件版本适配的标签并发行，两者的配套关系请参见"[开放项目与CANN版本配套表](https://gitee.com/ascend/cann-community/blob/master/README.md#cannversionmap)"。**需注意，为确保您的源码定制开发顺利进行，请选择配套的CANN版本与GitCode标签源码，使用master分支可能存在版本不匹配风险。**

- 本项目支持的固件驱动版本与配套CANN软件支持的固件驱动版本相同，开发者可通过“[昇腾社区-固件与驱动](https://www.hiascend.com/hardware/firmware-drivers/community?product=2&model=28)”，根据产品型号与CANN软件版本获取配套的固件与驱动。

## 目录结构说明

ops-math项目关键目录如下：

```
├── build.sh                       # 项目工程编译脚本
├── cmake                          # 项目工程编译目录
├── CMakeLists.txt
├── common
│   ├── include                    # 项目公共头文件
│   └── src                        # 项目公共接口实现源代码
├── docs                           # 项目内算子使用说明和文档介绍
├── example                        # 使用示例:算子分类目录
│   ├── add_example                # 示例：算子名
│   │   ├── CMakeLists.txt         # 算子编译配置文件，保留原文件即可   
│   │   ├── examples               # 算子使用示例
│   │   ├── graph_plugin           # 算子构图相关目录
│   │   ├── op_host                # 算子信息库、Tiling、InferShape相关实现目录
│   │   │   └── op_api             # 算子aclnn接口实现目录
│   │   ├── op_kernel              # 算子kernel目录
│   │   └── README.md              # 算子说明文档
│   └── CMakeLists.txt             # 算子编译配置文件，保留原文件即可
├── LICENSE
├── conversion                     # conversion类算子所有交付件，包括算子实现、构图等
├── math                           # math类算子所有交付件，包括算子实现、构图等
│   ├── abs                        # math类算子中的abs算子
│   │   ├── CMakeLists.txt         # 算子编译配置文件
│   │   ├── docs                   # 算子说明文档
│   │   ├── examples               # 算子使用示例
│   │   ├── graph_plugin           # 算子构图相关目录
│   │   ├── op_host                # 算子信息库、Tiling、InferShape相关实现目录
│   │   │   └── op_api             # 算子aclnn接口实现目录
│   │   ├── op_kernel              # 算子kernel目录
│   │   └── README.md              # 算子说明文档
│   ├── ...
│   └── CMakeLists.txt             # 算子编译配置文件
├── README.md
└── scripts                        # 脚本目录，包含自定义算子、kernel构建相关配置文件
```

## 环境准备
ops-math项目支持源码编译，进行源码编译前，请根据如下步骤完成相关环境准备。

1. **获取软件包**

   请参见"[开放项目与CANN版本配套表](https://gitee.com/ascend/cann-community/blob/master/README.md#cannversionmap)"获取对应的CANN软件包`Ascend-cann-xxx_<cann_version>_linux-<arch>.run`。

   为确保您的源码定制开发顺利，请选择与CANN版本配套的GitCode分支源码，使用master分支可能存在版本不匹配风险。

2. **安装软件包**

   注意，执行安装命令时，请确保安装用户对软件包具有可执行权限。

   基础环境的搭建请参见《[CANN 软件安装指南](https://www.hiascend.com/document/redirect/CannCommunityInstSoftware)》，按要求完成NPU驱动和固件、`Ascend-cann-xxx_<cann_version>_linux-<arch>.run`软件包的安装。

3. **安装依赖**

   ops-math源码编译用到的依赖如下，请确保已安装并且满足版本要求。

   - python >= 3.7.0
   - gcc >= 7.3.0
   - cmake >= 3.16.0
   - pigz >= 2.8
   - googletest（可选，仅执行UT时依赖，建议版本 [release-1.11.0](https://github.com/google/googletest/releases/tag/release-1.11.0)）

      以[googletest源码](https://github.com/google/googletest.git)编译安装为例，安装命令如下：  
      
     ```bash
     mkdir temp && cd temp                # 在googletest源码根目录下创建临时目录并进入
     cmake .. -DCMAKE_CXX_FLAGS="-fPIC -D_GLIBCXX_USE_CXX11_ABI=0"
     make
     make install                         # root用户安装googletest
     # sudo make install                  # 非root用户安装googletest
     ```
   - 本项目需要使用的python依赖包，具体参见工程目录中requirements.txt，可通过如下命令一键安装：
     ```bash
     pip3 install -r requirements.txt
     ```

4. **环境变量配置**

    根据实际场景，选择合适的命令。

    ```bash
    # 默认路径安装，以root用户为例（非root用户，将/usr/local替换为${HOME}）
    source /usr/local/Ascend/ascend-xxx/set_env.sh
    # 指定路径安装
    # source ${install-path}/ascend-xxx/set_env.sh
    ```

## 源码下载
开发者可通过如下命令下载本项目源码：
  ```bash
git clone -b ${tag_version} https://gitcode.com/cann/ops-math-dev.git
  ```
\$\{tag\_version\}请替换为具体的标签名称，本项目与CANN版本配套关系请参见[开放项目与CANN版本配套表](https://gitee.com/ascend/cann-community/blob/master/README.md#cannversionmap)。

## 编译执行
基于CANN软件包`Ascend-cann-xxx_<cann_version>_linux-<arch>.run`进行算子源码定制化修改时，支持使用[自定义算子包](#自定义算子包)和[ops-math包](#ops-math包)方式进行编译和安装。

使用场景说明：

- 如需修改CANN软件包中部分算子，推荐使用**自定义算子包**方式。
- 如需升级ops-math仓中全量算子，推荐使用**ops-math包**方式。

### 自定义算子包

1. **编译自定义算子包。**

    进入本项目根目录，执行如下编译命令：
    
    ```bash
    # 方式1：编译所有算子
    bash build.sh --package --soc=${soc_version} --vendor_name=customize
    # 方式2：编译指定算子，如op1、op2
    # bash build.sh --package --soc=${soc_version} --vendor_name=customize --ops=${op1,op2,...}
    ```
    - --soc：\$\{soc\_version\}表示NPU型号，可通过`npu-smi info`命令查询获得。
    - --vendor_name：\$\{vendor\_name\}表示构建自定义算子包，当前只支持customize。
    - --ops（可选）：**仅编译指定算子场景设置**。\$\{op1,op2,...\}表示待编译的算子，多个算子之间使用英文逗号”,“分隔。
    
    若提示如下信息，则说明编译成功。
    ```bash
    Self-extractable archive "custom-ops-math-${SYSTEM_INFO}.run" successfully created.
    ```
    编译成功后，run包存放于build_out目录下。

2. **安装自定义算子包。**
    ```bash
    ./custom-ops-math-${SYSTEM_INFO}.run
    ```
    安装完成后，custom包存储于`${ASCEND_CUSTOM_PATH}/ascend-xxx/latest/opp/vendor`路径，\$\{SYSTEM\_INFO\}表示操作系统信息。

### ops-math包

1. **编译ops-math包。**
   
    进入本项目根目录，执行如下编译命令：

    ```bash
    bash build.sh --package
    ```
   若提示如下信息，则说明编译成功。

   ```bash
   Self-extractable archive "CANN-ops-math-${SYSTEM_INFO}.run" successfully created.
   ```
   编译成功后，run包存放于build_out目录下。    

2. **安装ops-math包。**
   
    ```bash
    ./CANN-ops-math-${SYSTEM_INFO}.run --full --quite 
    ```
    安装完成后，ops-math包存储于`${ASCEND_HOME_PATH}/ascend-xxx/latest/opp`路径，\$\{SYSTEM\_INFO\}表示操作系统信息。如需自定义生成目录，可使用"--install"参数指定。


## 本地验证 
安装完编译生成的包后，可执行UT（Unit Test单元测试用例）验证功能是否正常。

注意，执行UT用例依赖googletest单元测试框架，具体介绍请参见[googletest官网](https://google.github.io/googletest/advanced.html#running-a-subset-of-the-tests)。

### 编译执行所有算子UT用例
进入本仓代码根目录，依次执行如下命令：

 ```bash
build.sh --ops_cpp_proto_utest  # 编译所有算子的单元测试用例
xxx # 执行所有算子的单元测试用例
 ```

### 编译执行单算子UT用例

 ```bash
xxx  # 编译单算子的单元测试用例
xxx # 执行单算子的单元测试用例
 ```


## 相关文档 

为方便开发者学习本项目，请先访问[docs目录](docs/README.md)，按需获取对应文档，文档内容包括：

| 文档 |  说明   |
|---------|--------|
|[基本概念](docs/README.md#基本概念)|介绍项目相关的基础概念和特性，例如术语（包括量化、稀疏等）、算子数据类型或数据格式等。|
|[算子清单](docs/README.md#算子清单)|介绍项目包含的所有算子清单。|
|[算子接口（aclnn）](docs/README.md#算子接口（aclnn）)|介绍项目包含的所有aclnn前缀的算子API，通过该API可直调算子。|
|[图融合规则](docs/README.md#图融合规则)|介绍项目支持的所有图融合规则。|
|[算子开发样例](docs/README.md#算子开发样例)|介绍实现本项目算子的开发流程，包括算子原型定义、Kernel实现、Tiling策略、接口开发等。|
|[算子调用样例](docs/README.md#算子调用样例)|介绍不同场景下调用算子的方式，方便您快速在AI业务中应用。|
|[参考文档](docs/README.md#参考文档)|介绍项目相关的产品手册，例如《应用开发指南》、《算子加速库接口参考》等。|

## 贡献指南 

ops-math项目欢迎广大开发者体验并参与贡献，在参与社区贡献之前。请参见[cann-community](https://gitcode.com/cann/community)了解行为准则，进行CLA协议签署，以及参与源码仓贡献的详细流程。

开发者准备本地代码与提交PR时需要重点关注如下几点：

1. 提交PR时，请按照PR模板仔细填写本次PR的业务背景、目的、方案等信息。
2. 若您的修改不是简单的bug修复，而是涉及到新增特性、新增接口、新增配置参数或者修改代码流程等，请务必先通过Issue进行方案讨论，以避免您的代码被拒绝合入。若您不确定本次修改是否可被归为“简单的bug修复”，亦可通过提交Issue进行方案讨论。


## 许可证 
[CANN Open Software License Agreement Version 1.0](LICENSE)
