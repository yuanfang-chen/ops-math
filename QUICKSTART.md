# 算子开发快速入门：基于ops-math仓库

本指南旨在帮助你快速上手基于`ops-math`算子仓的算子开发。我们将从环境搭建开始，完整走通一个算子的编译、部署、开发、调试和验证的全流程。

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



