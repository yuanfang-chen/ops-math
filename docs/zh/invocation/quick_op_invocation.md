# 算子调用

## 使用须知

- 前提条件：调用项目算子前，请先参考[环境部署](../install/quick_install.md)完成基础环境搭建和源码下载。
- 算子范围：可调用的项目算子范围参见[算子列表](../op_list.md)，算子对应的aclnn接口参见[aclnn列表](../op_api_list.md)。
- build.sh：基于build.sh实现算子调用，命令选项通过`bash build.sh --help`查看，参数介绍参考[build参数说明](../install/build.md)。
- 算子调用方式：目前算子支持aclnn API（推荐）和图模式调用，调用原理和流程详见[算子调用方式](op_invocation.md)。

通过项目根目录build.sh执行算子和UT用例。目前算子支持aclnn API（推荐）和图模式调用，调用原理和流程详见[算子调用方式](op_invocation.md)。

## 基于已发布版本执行算子样例
xx

## 基于源码执行算子样例

> **说明**：Ascend 950PR产品使用仿真执行算子样例，请见[仿真指导](../debug/op_debug_prof.md#方式二针对ascend-950pr)。

- 基于**自定义算子包**执行算子样例，包安装后，执行如下命令：

    ```bash
    bash build.sh --run_example ${op} ${mode} ${pkg_mode} [--vendor_name=${vendor_name}] [--soc=${soc_version}] [--experimental]
    # 以Abs算子example执行为例
    # bash build.sh --run_example abs eager cust --vendor_name=custom
    # 以Abs算子experimental执行为例
    # bash build.sh --experimental --run_example abs eager cust --vendor_name=custom
    ```

    - \$\{op\}：表示待执行算子，算子名小写下划线形式，如abs。
    - \$\{mode\}：表示执行模式，目前支持eager（aclnn调用）、graph（图模式调用）。
    - \$\{pkg_mode\}：表示包模式，目前仅支持cust，即自定义算子包。         
    - \$\{vendor\_name\}（可选）：与构建的自定义算子包设置一致，默认名为custom。        
    - \$\{soc_version\}（可选）：表示NPU型号。
    - \$\{experimental\}（可选）：表示执行用户保存在experimental贡献目录下的算子。
    
    说明：\$\{mode\}为graph时，不指定\$\{pkg_mode\}和\$\{vendor\_name\}

- 基于**ops-math包**执行算子样例，安装后，执行如下命令：

    ```bash
    bash build.sh --run_example ${op} ${mode} [--soc=${soc_version}]
    # 以Abs算子example执行为例
    # bash build.sh --run_example abs eager
    ```
    
    - \$\{op\}：表示待执行算子，算子名小写下划线形式，如abs。
    - \$\{mode\}：表示算子执行模式，目前支持eager（aclnn调用）、graph（图模式调用）。
    - \$\{soc_version\}（可选）：表示NPU型号。
    
- 基于**ops-math静态库**执行算子样例：

    1. **前提条件**

        ops-math静态库依赖于ops-legacy静态库，将上述静态库准备好，解压并将所有lib64、include目录移动至统一目录\$\{static\_lib\_path\}下。

        > 说明：ops-legacy静态库```cann-${soc_name}-ops-legacy-static_${cann_version}_linux-${arch}.tar.gz```可通过单击[下载链接](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-release/software/master)获取，ops-math静态库暂未提供软件包，请通过本地编译生成。

    2. **创建run.sh**

        在待执行算子`examples/test_aclnn_${op_name}.cpp`同级目录下创建run.sh文件。

        以Abs算子执行test_aclnn_abs.cpp为例，示例如下:

        ```bash
        # 静态库文件路径
        static_lib_path=""

        # 环境变量生效
        if [ -n "$ASCEND_INSTALL_PATH" ]; then
            _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
        elif [ -n "$ASCEND_HOME_PATH" ]; then
            _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
        else
            _ASCEND_INSTALL_PATH="/usr/local/Ascend/cann"
        fi

        source ${_ASCEND_INSTALL_PATH}/bin/setenv.bash

        # 编译可执行文件
        g++ test_aclnn_abs.cpp \
        -I ${static_lib_path}/include \
        -L ${static_lib_path}/lib64 \
        -I ${_ASCEND_INSTALL_PATH}/include \
        -I ${_ASCEND_INSTALL_PATH}/include/aclnnop \
        -L ${_ASCEND_INSTALL_PATH}/lib64 \
        -Wl,--allow-multiple-definition \
        -Wl,--start-group -lcann_math_static -lcann_legacy_static -Wl,--end-group -lgraph -lgraph_base \
        -lpthread -lmmpa -lmetadef -lascendalog -lregister -lopp_registry -lops_base -lascendcl -ltiling_api -lplatform \
        -ldl -lc_sec -lnnopbase -lruntime -lerror_manager -lunified_dlog \
        -o test_aclnn_abs   # 替换为实际算子可执行文件名

        # 执行程序
        ./test_aclnn_abs
        ```

        \$\{static\_lib\_path\}表示静态库统一放置路径； \$\{ASCEND\_INSTALL\_PATH\}已通过环境变量配置，表示CANN toolkit包安装路径； 最终可执行文件名请替换为**实际算子可执行文件名**。  
        
        其中lcann\_math\_static、lcann\_legacy\_static表示算子依赖的静态库文件，从静态库统一放置路径\$\{static\_lib\_path\}中获取； 
        lgraph、lmetadef等表示算子依赖的底层库文件，可在CANN toolkit包获取。 
        
    3. **执行run.sh**

        ```bash
        bash run.sh
        ```

无论上述哪种方式，算子样例执行后会打印结果，以Abs算子为例：

```
abs result[0] is: 1.000000
abs result[1] is: 1.000000
abs result[2] is: 1.000000
abs result[3] is: 2.000000
abs result[4] is: 2.000000
abs result[5] is: 2.000000
abs result[6] is: 3.000000
abs result[7] is: 3.000000
```
