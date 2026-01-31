# 使用spack快速搭建开发环境

针对新加入的开发人员，可以根据以下步骤快速搭建开发环境

## 一、本地快速构建

### 1. 运行脚本一键式搭建本地开发调试环境

prepare_cann_env.sh会一键式搭建spack环境并安装ops-math的全部依赖
```bash
# 进入代码根目录
cd ${local_repo_path}/ops-math
source spack/prepare_cann_env.sh
```

### 2. 执行构建

```
spack install
```

### 3. 查看产物位置

执行命令

```
spack location -i cann-ops-math
```

即可查看ops-math安装位置

## 二、修改代码后重新构建

### 1. 卸载已构建的产物
```
spack uninstall -y cann-ops-math
```
### 2. 移除已有变体并添加新变体

如果想指定不同的构建参数，可通过更换spack变体来实现
（不更改构建参数，可跳过此步骤）
```
spack remove cann-ops-math
spack add cann-ops-math +pkg +jit soc=ascend910b # 举例
```
### 3. 重新进行依赖解析
```
spack concretize -f
```
### 4. 重新构建
```
spack install
```
## 三、重新进入spack环境

开启新终端需要重新进入spack环境
```
spack env activate cann-8-5-0
```

## 四、ops-math的spack构建变体列表
| 变体              | 可选/必选  | 变体说明                                                                         |
|------------------|--------|------------------------------------------------------------------------------|
| j=${n}           | 可选     | 指定编译线程数，${n}为具体线程数，默认值为8（如：j=8）；若线程数超过CPU核心数，会自动调整为CPU核心数。                   |
| O=${n}           | 可选     | 指定编译优化级别，支持O0/O1/O2/O3（如：O=O3），${n}为优化级别标识。                                   |
| +u               | 可选     | 启用单元测试（UT）编译模式，编译所有UT目标。                                                     |
| ops=${n}            | 可选     | 指定待编译的算子，如：add,add_lora，多个算子用英文逗号“,”分隔，不可与ophost、opapi、opgraph同时使用。 |
| soc=${n}            | 可选     | 指定NPU型号，每次编译只支持1个NPU型号。                                           |
| +jit            | 可选     | 配置后，表示不编译算子的二进制文件。                                                           |
| vendor_name=${n}    | 可选     | 指定自定义算子包的名称，默认值为custom。                                                      |
| +debug          | 可选     | 启用调试模式。                                                                      |
| +cov            | 可选     | 预留参数，开发者暂不需要关注。                                                              |
| +noexec         | 可选     | 仅编译单元测试二进制文件，不自动执行编译后的UT可执行文件。                                               |
| +opkernel       | 可选     | 编译二进制内核(kernel日志存放在build/binary/${soc}/bin/build_log下)。                                                                     |
| +pkg            | 可选     | 生成安装包，不可与-u（UT模式）或ophost、opapi、opgraph同时使用。                            |
| +disable_asan   | 可选     | 禁用ASAN（AddressSanitizer）内存检测功能。                                              |
| +valgrind       | 可选     | 预留参数，开发者暂不需要关注。                                                              |
| +ophost         | 可选     | 编译libophost_math.so库，不可与pkg、ops同时使用。                                     |
| +opapi          | 可选     | 编译libopapi_math.so库，不可与pkg、ops同时使用。                                      |
| +opgraph        | 可选     | 编译libopgraph_math.so库，不可与pkg、ops同时使用。                                    |
| +ophost_test    | 可选     | 编译ophost相关单元测试，与u ophost组合等效。                                             |
| +opapi_test     | 可选     | 编译opapi相关单元测试，与u opapi组合等效。                                               |
| +opgraph_test   | 可选     | 预留参数，开发者暂不需要关注。                                                              |
| +opkernel_test  | 可选     | 编译opkernel相关单元测试，与u opkernel组合等效。                                         |
| +run_example    | 可选     | 编译指定算子及模式的样例并执行编译后的可执行文件。                                                    |
| genop=${n}          | 可选     | 创建AI Core自定义算子初始目录。                                                          |
| genop_aicpu=${n}    | 可选     | 创建AI CPU自定义算子初始目录。                                                           |
| +experimental  | 可选      | 编译experimental目录下的用户算子。                                                           |
| +install_with_package | 可选 | 通过run包直接安装，需要指定soc，目前支持ascend910b和ascend910_093

## 五. 更多spack操作请参考官方文档

https://spack.readthedocs.io/en/latest/