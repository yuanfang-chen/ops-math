# ops-math

## 🔥Latest News

- [2026/01] 新增[QuickStart](docs/QUICKSTART.md)，指导新手零基础入门算子项目部署（支持Docker环境）、算子开发和贡献流程。
- [2025/12] 开源算子支持Ascend 950PR/Ascend 950DT，可以通过CANN Simulator仿真工具开发调试；在add算子中增加了<<<>>>kernel异构调用示例，方便用户自定义使用；在多个类别中新支持算子[concat](conversion/concat/)、[lerp](math/lerp/)、[drop_out_v3](random/drop_out_v3/)等。
- [2025/11] 完善多个算子README描述，改进算子开发实例文档及example。
- [2025/10] 新增experimental目录，完善[贡献指南](CONTRIBUTING.md)，支持开发者调试并贡献自定义算子。
- [2025/09] ops-math项目首次上线。

## 🚀概述

ops-math是CANN算子库中提供数学类计算的基础算子库，包括math类、conversion类等，其在架构图中的位置如下。

<img src="docs/zh/figures/architecture.png" alt="架构图"  width="700px" height="320px">

本项目的**全量算子和算子接口范围**（aclnn API）请参见[算子列表](docs/zh/op_list.md)和[aclnn API列表](docs/zh/op_api_list.md)。

## 📌版本配套

本项目源码会跟随CANN软件版本发布，关于CANN软件版本与本项目标签的对应关系请参阅[release仓库](https://gitcode.com/cann/release-management)中的相应版本说明。
请注意，为确保您的源码定制开发顺利进行，请选择配套的CANN版本与Gitcode标签源码，使用master分支可能存在版本不匹配的风险。

## 🛠️环境准备

[环境部署](docs/zh/install/quick_install.md)是QuickStart和各类教程的操作前提，请先完成基础环境搭建，包括NPU驱动和CANN包安装等。

## ⬇️源码下载

检查环境中CANN版本，根据版本配套要求下载对应分支源码，\$\{tag\_version\}表示分支标签名。

```bash
git clone -b ${tag_version} https://gitcode.com/cann/ops-math.git
```
说明：对于WebIDE环境，已默认提供最新商发版CANN配套源码，如需获取其他版本源码，参考上述命令获取。

## ⚡快速入门

准备好环境和源码后，参考[QuickStart](docs/QUICKSTART.md)从零到一快速体验项目是如何进行源码编译、算子调用/开发/调试等。

## 📖学习教程

完成QuickStart学习后，若希望深入了解和体验项目各项能力，请访问下述详细教程。

- [源码构建](docs/zh/install/compile.md)：提供多种源码编译方法。

- [算子调用](docs/zh/invocation/quick_op_invocation.md)：提供不同场景下执行算子样例的方法。

- [算子开发](docs/zh/develop/aicore_develop_guide.md)：提供算子端到端开发指南，从零学习创建算子工程、实现Tiling和Kernel核心交付件。

- [算子调试调优](docs/zh/debug/op_debug_prof.md)：提供常见算子调试和调优方法，如DumpTensor、msProf、Simulator等。

除此外，还提供其他文档教程，例如算子接口文档（aclnn API）、build参数说明、术语等，更多文档请访问[docs](docs/README.md)。

## 💬相关信息

- [目录结构](docs/zh/install/dir_structure.md)
- [贡献指南](CONTRIBUTING.md)
- [安全声明](SECURITY.md)
- [许可证](LICENSE)
- [所属SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/ops-basic)

本项目功能和文档正在持续更新和完善中，欢迎您关注最新版本。

- **问题反馈**：通过GitCode[【Issues】](https://gitcode.com/cann/ops-math/issues)提交问题。
- **社区互动**：通过GitCode[【讨论】](https://gitcode.com/cann/ops-math/discussions)参与交流。
- **技术专栏**：通过GitCode[【Wiki】](https://gitcode.com/cann/ops-math/wiki)获取技术文章。
