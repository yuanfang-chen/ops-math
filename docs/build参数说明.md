# build参数说明

## 简介
build.sh脚本是本代码仓库的构建脚本，支持构建多种目标库（如 ophost/opapi/opgraph/tiling等）、自定义算子、执行单元测试、生成安装包等功能，构建时可以通过多个参数配置指定构建目标，设置构建参数等。


## 使用方法 
1. **配置环境变量**
   
   参考[ops-math环境准备](./../README.md#环境准备)中“环境变量配置”完成环境变量配置。
   ```bash
   # 默认路径安装，以root用户为例
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   ```
2. **构建命令格式**

   示例如下：
   ```bash
   bash build.sh --package --soc=${soc_version} --vendor_name=[${vendor_name}] --ops=[${op1,op2,...}]
   ```
    参数说明：
    - --package: 执行安装包构建
    - --soc: 配置soc芯片，必选
    - --vendor_name：配置开发者自定义包名，可选
    - --ops：配置需要构建的开发者自定义算子名，可选

## 参数说明
build.sh构建时，可通过"--help"命令查看所有命令的帮助信息：
```bash
bash build.sh --help
```

详细参数介绍见下表：

| 参数名                | 可选/必选 | 参数说明                                                                                                     |
|--------------------|-----------|----------------------------------------------------------------------------------------------------------|
| `-j${n}`           | 可选      | 指定编译线程数，`n` 为具体线程数，默认值为 8；若线程数超过CPU核心数，会自动调整为CPU核心数。                                                     |
| `-v`               | 可选      | 查看 CMake 编译编译配置信息。                                                                                       |
| `-O${n}`           | 可选      | 指定编译优化级别，支持 `O0`/`O1`/`O2`/`O3`，`n` 为优化级别标识。                                                             |
| `-u`               | 可选      | 启用单元测试（UT）编译模式，编译所有UT目标。                                                                                 |
| `--help`，`-h`      | 可选      | 打印脚本使用帮助信息。                                                                                              |
| `--ops`            | 可选      | 指定要编译的自定义算子，如：`add`，`add_lora`，多个算子用英文逗号 `,` 分隔。                                                         |
| `--soc`            | 可选      | 指定编译目标NPU芯片型号，如：ascend310p，ascend910b，多个SoC用英文逗号 `,` 分隔。                                                 |
| `--vendor_name`    | 可选      | 指定自定义算子包的名称（如`customize`），默认值为 `customize`；启用此参数会自动开启 `ENABLE_CUSTOM=TRUE`。                      |
| `--debug`          | 可选      | 启用调试模式（添加 ENABLE_DEBUG=TRUE CMake 选项）。                                                                   |
| `--cov`            | 可选      | 本地编译单元测试时，启用代码覆盖率统计功能。                                                                                   |
| `--noexec`         | 可选      | 仅编译单元测试二进制文件，不自动执行编译后的UT可执行文件。                                                                           |
| `--aicpu`          | 可选      | 仅编译 AICPU 任务（设置 `AICPU_ONLY=TRUE`）。                                                                      |
| `--opkernel`       | 可选      | 编译二进制内核（设置 `ENABLE_BINARY=TRUE`）。                                                                        |
| `--package`        | 可选      | 生成安装包（设置 `ENABLE_PACKAGE=TRUE`）；不可与 `-u`（UT模式）或 `--ophost`/`--opapi`/`--opgraph`/`--opkernel`（单个库编译）同时使用。 |
| `--disable_asan`   | 可选      | 禁用 ASAN（AddressSanitizer）内存检测功能（设置 `ENABLE_ASAN=FALSE`）。                                                 |
| `--valgrind`       | 可选      | 启用 Valgrind 工具运行单元测试；启用后会自动禁用 ASAN、设置 `--noexec`（不自动执行UT）和 `--debug`（调试模式）。                              |
| `--make_clean_all` | 可选      | 执行完全清理操作（删除所有编译相关文件），执行后脚本退出。                                                                            |
| `--make_clean`     | 可选      | 执行基础清理操作（清理编译产物），执行后脚本退出。                                                                                |
| `--ophost`         | 可选      | 编译 `libophost_math.so` 库，不可与 `--package` 同时使用。                                                           |
| `--opapi`          | 可选      | 编译 `libopapi_math.so` 库，不可与 `--package` 同时使用。                                                            |
| `--opgraph`        | 可选      | 编译 `libopgraph_math.so` 库，不可与 `--package` 同时使用。                                                          |
| `--ophost_test`    | 可选      | 编译 `ophost` 相关单元测试，启用后强制开启UT模式（`ENABLE_TEST=TRUE`）。                                        |
| `--opapi_test`     | 可选      | 编译 `opapi` 相关单元测试，启用后强制开启UT模式（`ENABLE_TEST=TRUE`）。                                         |
| `--opgraph_test`   | 可选      | 编译 `opgraph` 相关单元测试，启用后强制开启UT模式（`ENABLE_TEST=TRUE`）。                                       |
| `--opkernel_test`  | 可选      | 编译 `opkernel` 相关单元测试，启用后强制开启UT模式（`ENABLE_TEST=TRUE`）。                                      |
