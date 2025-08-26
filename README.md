# ops-math

## 最新动态🔥

| 变更说明           | 变更时间       |
|----------------|------------|
| ops-math仓源码首次开放| 2025-09-30 |

## 概述

本项目是[CANN](https://hiascend.com/software/cann) （Compute Architecture for Neural Networks）算子库中提供数学计算能力的基础算子库，简称ops-math，涵盖了常见的张量加、减、乘、除等操作。
ops-math在CANN架构中的位置如下图所示：

![原理图](docs/figures/architecture.png)

算子库提供了丰富的深度优化、硬件亲和的高性能算子，为AI网络在昇腾硬件上加速计算奠定基础。这些算子可分为高阶算子、基础算子和算子框架层，自上而下，上层算子运行依赖下层算子。具体来说，高阶算子依赖基础算子，而所有算子都依赖底层框架。

算子库按功能可划分为：

- ops-nn：指神经网络（Neural Network，NN）类算子仓，提供诸如Matmul等算子。
- ops-cv：指计算机视觉（Computer Vision）类算子仓，提供诸如GridSample等算子。
- ops-transformer：指transformer类大模型算子仓，提供诸如FlashAttention、MoE（Mixture of Experts）等算子。
- **ops-math（本项目）**：指数学类基础算子仓，提供诸如Add、Abs等算子。
- ops-base：指算子基础框架仓，提供基础的调度能力（如Tensor创建/释放、workspace复用等）和公共依赖项（如公共头文件、公共结构体、公共调度框架等）。

通过本项目希望开发者能掌握单算子模式、图模式以及主流AI框架（如PyTorch等）调用算子的方法，深入了解算子的开发过程，在实际业务中开发高性能算子，从而实现模型在NPU上的加速计算。

## 版本配套说明

- 本项目会创建与CANN软件版本适配的标签并发行，两者的配套关系请参见"[开放项目与CANN版本配套表](https://gitee.com/ascend/cann-community/blob/master/README.md#cannversionmap)"。**需注意，为确保您的源码定制开发顺利进行，请选择配套的CANN版本与GitCode标签源码，使用master分支可能存在版本不匹配风险。**

- 本项目支持的固件驱动版本与配套CANN软件支持的固件驱动版本相同，开发者可通过“[昇腾社区-固件与驱动](https://www.hiascend.com/hardware/firmware-drivers/community?product=2&model=28)”，根据产品型号与CANN软件版本获取配套的固件与驱动。

## 目录结构说明

ops-math项目的关键目录如下：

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
│   │   ├── op_host                # 算子信息库、tiling、infershape相关实现目录
│   │   │   └── op_api             # 算子aclnn接口实现目录
│   │   ├── op_kernel              # 算子kernel目录
│   │   └── README.md              # 算子说明文档
│   └── CMakeLists.txt             # 算子编译配置文件，保留原文件即可
├── LICENSE
├── conversion                     # conversion类算子所有交付件，包括算子实现、构图等
├── math                           # math类算子所有交付件，包括算子实现、构图等
│   ├── abs
│   ├── is_finite                  # math类算子中的is_finite算子
│   │   ├── CMakeLists.txt         # 算子编译配置文件
│   │   ├── docs                   # 算子说明文档
│   │   ├── examples               # 算子使用示例
│   │   ├── graph_plugin           # 算子构图相关目录
│   │   ├── op_host                # 算子信息库、tiling、infershape相关实现目录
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

   请参见"[开放项目与CANN版本配套表](https://gitee.com/ascend/cann-community/blob/master/README.md#cannversionmap)"获取对应的CANN开发套件包`Ascend-cann-toolkit_<cann_version>_linux-<arch>.run`和算子基础框架包`CANN-ops-base-<cann_version>-linux.<arch>.run`。

   - 为确保您的源码定制开发顺利进行，请选择配套的CANN版本与GitCode分支源码，使用master分支可能存在版本不匹配的风险。
   - 硬件配套和支持的操作系统、内核版本要求请参考[兼容性查询助手](https://www.hiascend.com/hardware/compatibility)。
   - 安装软件包之前，请确保已完成NPU驱动和固件安装，具体操作参见[用户手册](https://hiascend.com/document/redirect/CannCommunityInstSoftware)中“安装NPU驱动和固件”章节。

2. **安装依赖**

   ops-math源码编译用到的依赖如下，其中python、gcc安装方法请参见配套版本的[用户手册](https://hiascend.com/document/redirect/CannCommunityInstSoftware)。

   - python >= 3.7.0

   - gcc >= 7.3.0

   - cmake >= 3.16.0
   
   - pigz >= 2.8
     
     pigz 自定义算子包打包依赖，建议版本[2.8](https://zlib.net/pigz)
     安装命令如下：
     ```bash
     apt-get install pigz
     ```

   - googletest
   
     可选，仅执行UT时依赖，建议版本 [release-1.11.0](https://github.com/google/googletest/releases/tag/release-1.11.0)
     如下以[googletest源码](https://github.com/google/googletest.git)编译安装为例，安装命令如下：

     ```bash
     mkdir temp && cd temp                # 在googletest源码根目录下创建临时目录并进入
     cmake .. -DCMAKE_CXX_FLAGS="-fPIC -D_GLIBCXX_USE_CXX11_ABI=0"
     make
     make install                         # root用户安装googletest
     # sudo make install                  # 非root用户安装googletest
     ```

   - 本项目需要使用的所有python依赖包，参见工程目录中requirements.txt文件，内容示例如下：

     ```bash
     pyyaml==6.0.2
     protobuf==3.20.0
     impl==0.1.2
     numpy==1.24.4
     tensorflow==2.20.0
     torch==2.4.0
     ```
     通过如下命令，可以一链安装所有的依赖包：
     ```
     pip3 install -r requirements.txt
     ```

3. **安装软件包**

   执行安装命令时，请确保安装用户对软件包具有可执行权限。

   - 使用默认路径安装

     ```bash
     # CANN开发套件包安装命令示例：
     ./Ascend-cann-toolkit_<cann_version>_linux-<arch>.run --install
     # 算子基础框架包安装命令示例：
     ./CANN-ops-base-<cann_version>-linux.<arch>.run --full --quite
     ```

     - 若使用root用户安装，安装完成后CANN开发套件包存储在`/usr/local/Ascend/ascend-toolkit/latest`路径；算子基础框架包存储在`/usr/local/Ascend/latest/ops-base`路径。
     - 若使用非root用户安装，安装完成后CANN开发套件包存储在`${HOME}/Ascend/ascend-toolkit/latest`路径；算子基础框架包存储在`$HOME/Ascend/latest/ops-base`路径。

   - 指定路径安装

     ```bash
     # CANN开发套件包安装命令示例：
     ./Ascend-cann-toolkit_<cann_version>_linux-<arch>.run --install --install-path=${install_path}
     # 算子基础框架包安装命令示例：
     ./CANN-ops-base-<cann_version>-linux.<arch>.run --full --quite --install-path=${install_path}
     ```

     安装完成后，CANN开发套件包存储在`${install_path}/ascend-toolkit/latest`路径；算子基础框架包存储在`${install_path}/latest/ops-base`指定路径。

4. **设置环境变量**

   - 默认路径，root用户安装

     ```bash
     source /usr/local/Ascend/ascend-toolkit/set_env.sh
     ```

   - 默认路径，非root用户安装

     ```bash
     source $HOME/Ascend/ascend-toolkit/set_env.sh
     ```

   - 指定路径安装

     ```bash
     source ${install_path}/ascend-toolkit/set_env.sh
     ```

   **注意：若环境中已安装多个版本的CANN软件包，设置上述环境变量时，请确保${install_path}/ascend-toolkit/latest目录指向的是配套版本的软件包。**


## 源码下载
开发者可通过如下命令下载本项目源码：

  ```bash
git clone -b ${tag_version} https://gitcode.com/cann/ops-math-dev.git
  ```

${tag_version}请替换为具体的标签名称，本项目与CANN版本的配套关系可参见[开放项目与CANN版本配套表](https://gitee.com/ascend/cann-community/blob/master/README.md#cannversionmap)。


## 编译执行
场景说明：
- 基于**Ascend-cann-toolkit整包**进行算子源码定制化修改时，请使用[自定义算子包编译与安装](#自定义算子包编译与安装)方式，支持编译单个或所有算子，请根据实际情况选择。
- 基于**Ascend-cann-toolkit体验包（分包）** 进行算子源码定制化修改时，请使用[math包编译与安装](#math包编译与安装)方式，支持编译math-opp（适用于在线编译场景）或math-opp-kernel（适用于离线编译场景），若两种编译场景并存，两者都需要编译和安装，请根据实际情况选择。


### 自定义算子包编译与安装
- 编译所有算子

   进入本项目根目录，执行如下编译命令：

   ```bash
   bash build.sh --package --soc=ascend910b --vendor_name=customize    # 编译出custom_ops_math_${SYSTEM_INFO}.run包；若要编译多个soc版本，使用‘,’隔开
   ```
   其中--soc、 --vendor_name指定至少一个编译参数，若提示如下信息，则说明编译成功。

   ```bash
   Self-extractable archive "custom_ops_math_${SYSTEM_INFO}.run" successfully created.
   ```
   编译成功后，run包存储于build_out目录下。
- 编译指定算子

   支持编译本项目内单个或多个算子，进入本项目根目录，执行如下编译命令：

   ```bash
   bash build.sh --package --soc=ascend910b --vendor_name=customize --ops=add,add_lora # 编译出custom_ops_math_${SYSTEM_INFO}.run包；若要编译多个soc版本/多个算子，使用‘,’隔开
   ```
   其中--soc、--vendor_name、--ops必须指定至少一个编译参数，若提示如下信息，则说明编译成功。

   ```bash
   Self-extractable archive "custom_ops_math_${SYSTEM_INFO}.run" successfully created.
   ```
   编译成功后，run包存储于build_out目录下。

- 安装自定义算子包

   设置环境变量ASCEND_CUSTOM_PATH=${install_path}/ascend-toolkit/latest， 执行如下安装命令：

   ```bash
   ./custom_ops_math_${SYSTEM_INFO}.run
   ```

   安装完成后，custom包存储于ENV{ASCEND_CUSTOM_PATH}/ascend-toolkit/latest/opp/vendor路径。

### math包编译与安装
- math-opp包编译

   配置环境变量，如下：

   root用户：
   ```bash
   export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
   ```
   非root用户：
   ```
   export ASCEND_HOME_PATH=${install_path}/ascend-toolkit/latest
   ```

   进入本项目根目录，执行如下编译命令：

   ```bash
   bash build.sh --package
   ```

   若提示如下信息，则说明编译成功。

   ```bash
   Self-extractable archive "CANN-math-opp-${SYSTEM_INFO}.run" successfully created.
   ```
   编译成功后，run包存储于build_out目录下。

- 安装math-opp包

   设置环境变量ASCEND_CUSTOM_PATH=${install_path}/ascend-toolkit/latest，执行如下安装命令：

   ```bash
   ./CANN-math-opp-${SYSTEM_INFO}.run --full --quite --install-path=${install_path}
   ```

- math-opp-kernel包编译

   配置环境变量，如下：

   root用户：
   ```bash
   export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
   ```

   非root用户：
   ```bash
   export ASCEND_HOME_PATH=${install_path}/ascend-toolkit/latest
   ```

   进入本项目根目录，执行如下编译命令：

   ```bash
   bash build.sh --opkernel
   ```

   若提示如下信息，则说明编译成功。

   ```bash
   Self-extractable archive "CANN-math-opp-kernel-${SYSTEM_INFO}.run" successfully created.
   ```
   编译成功后，run包存储于build_out目录下。

- 安装math-opp-kernel包

   设置环境变量ASCEND_CUSTOM_PATH=${install_path}/ascend-toolkit/latest，执行如下安装命令：

   ```bash
   ./CANN-math-opp-kernel-${SYSTEM_INFO}.run --full --quite --install-path=${install_path}
   ```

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

| 内容  |  说明   |
|---------|--------|
|[产品文档](docs/README.md#产品文档)|介绍项目相关的所有产品手册，包括《应用开发指南》、《算子加速库接口参考》等。|
|[基本概念](docs/README.md#基本概念)|介绍项目相关的基础概念和特性，例如术语（包括量化、稀疏等）、算子数据类型或数据格式等。|
|[算子原型](docs/README.md#算子原型)|介绍项目包含的所有算子。|
|[算子接口](docs/README.md#算子接口（aclnn）)|介绍项目包含的所有算子API，即以aclnn为前缀的API。|
|[融合规则](docs/README.md#融合规则)|介绍项目包含的所有算子融合规则。|
|[算子开发示例](docs/README.md#算子开发示例)|介绍实现本项目算子的开发流程，包括算子原型定义、Kernel实现、Tiling策略、接口开发等。|
|[算子调用示例](docs/README.md#算子调用示例)|介绍不同场景下调用本项目算子的方法，方便您快速在AI业务中应用。|

## 贡献指南

ops-math项目欢迎广大开发者体验并参与贡献，在参与社区贡献之前。请参见[cann-community](https://gitcode.com/cann/community)了解行为准则，进行CLA协议签署，以及参与源码仓贡献的详细流程。

开发者准备本地代码与提交PR时需要重点关注如下几点：

1. 提交PR时，请按照PR模板仔细填写本次PR的业务背景、目的、方案等信息。
2. 若您的修改不是简单的bug修复，而是涉及到新增特性、新增接口、新增配置参数或者修改代码流程等，请务必先通过Issue进行方案讨论，以避免您的代码被拒绝合入。若您不确定本次修改是否可被归为“简单的bug修复”，亦可通过提交Issue进行方案讨论。


## 许可证
[CANN Open Software License Agreement Version 1.0](LICENSE)
