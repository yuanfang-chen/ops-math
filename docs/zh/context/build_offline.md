# 离线编译
离线编译是指在没有连接互联网的环境下，将软件源代码编译成可执行程序，并安装或配置到目标服务器上的过程。
本项目[算子调用](../invocation/quick_op_invocation.md)或[算子开发](../develop/aicore_develop_guide.md)过程中均需编译算子包，编译过程中会依赖一些开源第三方软件，这些软件联网时会自动下载，离线状态下无法直接下载。

本章提供了离线编译安装指导，在此之前请确保已按[环境部署](quick_install.md)完成基础环境搭建。
## 获取依赖
离线编译时，需手动安装如下依赖。

- 依赖json

下载[json](https://gitcode.com/cann-src-third-party/json/releases/download/v3.11.3/include.zip)，并放置到离线依赖包目录。

- 依赖makeself

下载[makeself](https://gitcode.com/cann-src-third-party/makeself/releases/download/release-2.5.0-patch1.0/makeself-release-2.5.0-patch1.tar.gz)，并放置到离线依赖包目录。

- 依赖eigen

下载[eigen](https://gitcode.com/cann-src-third-party/eigen/releases/download/3.4.0/eigen-3.4.0.tar.gz)，并放置到离线依赖包目录。

- 依赖protobuf

下载[protobuf](https://gitcode.com/cann-src-third-party/protobuf/releases/download/v25.1/protobuf-25.1.tar.gz)，并放置到离线依赖包目录。

- 依赖abseil-cpp

下载[abseil-cpp](https://gitcode.com/cann-src-third-party/abseil-cpp/releases/download/20230802.1/abseil-cpp-20230802.1.tar.gz)，并放置到离线依赖包目录。

## 自动解压依赖包
将上述所有依赖包下载到一个目录后，使用以下命令自动解压到 `third_party/` 目录：

```bash
bash build.sh --extract_deps=/path/to/packages
```

该命令会将依赖包解压到代码仓的 `third_party/` 目录下，并覆盖已存在的同名目录。

## 离线编译
解压完成后，直接执行编译命令即可，无需额外指定第三方库路径：

```bash
# 自定义算子包编译
bash build.sh --pkg --soc=${soc_version} [--vendor_name=${vendor_name}] [--ops=${op_list}]

# ops-math整包编译
bash build.sh --pkg [--jit] --soc=${soc_version}
```

**注意**：离线编译时无需指定 `--cann_3rd_lib_path` 参数，因为依赖包已经解压到约定的 `third_party/` 目录中。
