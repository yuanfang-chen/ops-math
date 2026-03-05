---
name: git-commit
description: 开发完成后自动提交代码，排除构建产物，生成规范commit消息。当用户完成开发需要提交代码、生成规范的commit消息、执行git提交时使用此skill。触发场景包括：用户提到"提交代码"、"commit"、"push"、"git提交"、"帮我提交"等，或者在算子开发、测试、文档更新完成后需要提交变更。
---

# Git 代码提交

## 执行流程

### Step 1: 前置检查

```bash
git branch --show-current  # 确认当前分支
git status                 # 检查工作区状态
git diff --stat            # 查看变更统计
```

**确认点**：
- [ ] 编译已通过
- [ ] 测试已通过（如适用）

### Step 2: 识别提交文件

**应提交**：
| 类型 | 模式 |
|-----|-----|
| 源代码 | `*.cpp`, `*.h`, `*.hpp` |
| 构建脚本 | `CMakeLists.txt`, `*.cmake` |
| 脚本 | `*.sh`, `*.py` |
| 文档 | `*.md` |

**应排除**：
| 类型 | 模式 |
|-----|-----|
| 构建产物 | `build/`, `build_out/` |
| 二进制 | `*.o`, `*.so`, `*.a`, `*.run` |
| 日志 | `*.log` |
| 本地配置 | `.claude/settings.local.json` |

### Step 3: 生成 Commit 消息

**格式**：
```
<类型>: <简短描述>

<详细说明（可选）>

修改文件:
- <文件路径>

Co-Authored-By: Claude <noreply@anthropic.com>
```

**类型说明**：
| 类型 | 说明 |
|-----|-----|
| `feat` | 新功能 |
| `fix` | Bug修复 |
| `refactor` | 代码重构 |
| `docs` | 文档更新 |
| `sync` | 代码同步 |
| `test` | 测试相关 |

### Step 4: 确认并提交

⚠️ **提交前展示**：
```
## 提交确认

### 变更文件 (N 个)
- ...

### 变更摘要
- ...

### Commit 消息
...

---
确认提交？(y/n)
```

**确认后执行**：
```bash
git add <文件列表>
git commit -m "<commit消息>"
git log -1 --stat  # 查看提交结果
```

## 执行检查清单

```
□ 1. 前置检查
    □ 编译通过
    □ 测试通过（如适用）
    □ 在正确的分支上

□ 2. 文件识别
    □ 识别所有变更文件
    □ 排除构建产物

□ 3. Commit 消息
    □ 类型正确
    □ 描述清晰

□ 4. 用户确认
    □ 展示文件列表
    □ 展示变更摘要
    □ 展示commit消息
    □ 获得用户确认

□ 5. 执行提交
    □ git add 成功
    □ git commit 成功
```

## 常见问题

### 撤销未 push 的 commit
```bash
git reset --soft HEAD~1  # 保留变更
git reset --hard HEAD~1  # 丢弃变更
```

### 修改最后一次 commit 消息
```bash
git commit --amend -m "新的commit消息"
```
