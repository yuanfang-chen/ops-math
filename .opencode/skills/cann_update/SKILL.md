---
name: cann_update
description: 更新cann包的版本，由客户提供cann包下载地址，帮助客户完成安装和配置
---

## 功能概述

本 skill 提供 CANN 包的下载、安装、验证一体化解决方案。

## 快速开始

### 完整流程（下载 + 安装 + 验证）

```bash
python .opencode/skills/cann_update/cann_manager.py \
  -u "https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-release/software/master/20260213000325157/aarch64/"
```

### 分步执行

```bash
# 1. 仅下载
python .opencode/skills/cann_update/cann_manager.py -u "URL" --download-only

# 2. 仅安装（需要先下载）
python .opencode/skills/cann_update/cann_manager.py -u "URL" --install-only

# 3. 仅验证（需要已安装）
python .opencode/skills/cann_update/cann_manager.py -u "URL" --verify-only \
  -i /mnt/workspace/gitCode/20260226
```

### 自定义参数

```bash
python .opencode/skills/cann_update/cann_manager.py \
  -u "URL" \
  -i /custom/path \
  -s ascend950 \
  -o add_example
```

## 脚本参数

| 参数 | 简写 | 说明 | 默认值 |
|-----|------|------|-------|
| --url | -u | CANN 包下载地址 | (必填) |
| --install-path | -i | 安装路径 | 自动生成 |
| --soc | -s | SOC 版本 | ascend950 |
| --ops | -o | 验证用算子 | add_example |
| --base-dir | -b | 工作目录 | /mnt/workspace/gitCode/xiechengxuan/ops-math |
| --log-dir | -l | 日志目录 | base-dir/logs |
| --download-only | - | 仅下载 | false |
| --install-only | - | 仅安装 | false |
| --verify-only | - | 仅验证 | false |

## 特性

- **并行下载**：两个 CANN 包同时下载，提升效率
- **日志分离**：详细日志保存到文件，屏幕仅显示关键信息
- **分步执行**：支持仅下载、仅安装、仅验证，满足不同需求

## 日志说明

- `logs/download_*.log` - 下载日志
- `logs/install_*.log` - 安装日志
- `logs/build.log` - 编译日志
- `logs/run_example.log` - 仿真日志

## 验证结果

验证成功后会显示：
- `[SUCCESSED] cannsim record executed successfully!`
- 报告目录：`build/cannsim_*/report/trace_core0.json`

## 技能文件

```
.opencode/skills/cann_update/
├── cann_manager.py    # 主脚本
├── SKILL.md          # 本文档
└── trace_core0.json  # 验证参考文件
```
