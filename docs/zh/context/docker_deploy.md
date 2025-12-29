# 环境安装

算子开发的第一步是准备一个包含CANN及算子仓前置依赖的环境，使用Docker镜像是最高效的方式。

**前提条件**：
*   **Docker环境**：宿主机已安装Docker引擎（版本1.11.2及以上）。
*   **驱动与固件**：宿主机已安装昇腾NPU的驱动与固件。安装指导详见《[CANN 软件安装指南](https://www.hiascend.com/document/redirect/CannCommunityInstSoftware)》。

## 1. 下载镜像
从[昇腾镜像仓库](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)拉取已预集成CANN软件包及`ops-math`所需依赖的镜像。

*   **操作步骤**：
    1.  以root用户登录宿主机。
    2.  执行拉取命令（请根据你的宿主机架构选择）：
        ```bash
        # 示例：拉取ARM架构的CANN开发镜像
        docker pull --platform=arm64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.10-ops
        # 示例：拉取X86架构的CANN开发镜像
        docker pull --platform=amd64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.10-ops
        ```
        > **注意**：镜像文件较大，下载需要一定时间。

## 2. Docker运行
拉取镜像后，需要以特定参数启动容器，以便容器内能访问宿主的昇腾设备。

```bash
docker run --name cann_container --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info -v /etc/ascend_install.info:/etc/ascend_install.info -it swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.10-ops bash
```
| 参数 | 说明 | 注意事项 |
| :--- | :--- | :--- |
| `--name cann_container` | 为容器指定名称，便于管理。 | 可自定义。 |
| `--device /dev/davinci0` | 核心：将宿主机的NPU设备卡映射到容器内，可指定映射多张NPU设备卡。 | 必须根据实际情况调整：`davinci0`对应系统中的第0张NPU卡。请先在宿主机执行 `npu-smi info`命令，根据输出显示的设备号（如`NPU 0`, `NPU 1`）来修改此编号。|
| `--device /dev/davinci_manager` | 映射NPU设备管理接口。 |  |
| `--device /dev/devmm_svm` | 映射设备内存管理接口。 |  |
| `--device /dev/hisi_hdc` | 映射主机与设备间的通信接口。 |  |
| `-v /usr/local/dcmi:/usr/local/dcmi` | 挂载设备容器管理接口（DCMI）相关工具和库。 | |
| `-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi` | 挂载`npu-smi`工具。 | 使容器内可以直接运行此命令来查询NPU状态和性能信息。|
| `-v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/` | 关键挂载：将宿主机的NPU驱动库映射到容器内。 | |
| `-v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info` | 挂载驱动版本信息文件。 | |
| `-v /etc/ascend_install.info:/etc/ascend_install.info` | 挂载CANN软件安装信息文件。 | |
| `-it` | `-i`（交互式）和 `-t`（分配伪终端）的组合参数。 | |
| `swr.cn-south-1.myhuaweicloud.com/ascendhub/8.5.0-910b-ubuntu22.04-py3.10-ops-x86` | 指定要运行的Docker镜像。 |请确保此镜像名和标签（tag）与你通过`docker pull`拉取的镜像完全一致。 |
| `bash` | 容器启动后立即执行的命令。 | |

## 3. 检查环境
进入容器后，验证环境和驱动是否正常。

*   **检查NPU设备**：
    ```bash
    # 运行npu-smi，若能正常显示设备信息，则驱动正常
    npu-smi info
    ```
*   **检查CANN安装**：
    ```bash
    # 查看CANN Toolkit版本信息
    cat /usr/local/Ascend/ascend-toolkit/latest/opp/version.info
    ```

**环境就绪意味着**：你已经拥有了一个“开箱即用”的算子开发沙箱。接下来，需要在这个沙箱里验证从源码到可运行算子的完整工具链。

## 4. 配置环境变量

    ```bash
   # 默认路径安装，以root用户为例（非root用户，将/usr/local替换为${HOME}）
   source /usr/local/Ascend/cann/set_env.sh
   # 指定路径安装
   # source ${install_path}/cann/set_env.sh
    ```

## 5. 下载源码

    ```bash
    # 下载项目源码，以master分支为例
    git clone https://gitcode.com/cann/ops-math.git
    # 安装根目录requirements.txt依赖
    pip3 install -r requirements.txt
    ```