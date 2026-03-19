# Codecheck Fix Agent

这是用于修正代码检查问题的专家 Agent，专门用于 Ascend Ops 开发环境。

## Usage

```
opencode agent run codecheck_fix --file=<file_path> --line=<line_number> --issue=<issue_type>
```

## 功能

1. 自动搜索库中类似的代码模式，查看其他人如何解决类似问题
2. 根据问题类型提供修正建议
3. 自动执行构建验证

## Supported Issues

- `magic_number`: 魔术数字问题
- `naming_convention`: 命名规范问题
- `line_too_long`: 行长度超过限制
- `missing_comment`: 缺少注释
- `code_style`: 代码风格问题
- `include_order`: 头文件顺序问题
- `variable_scope`: 变量作用域问题

## Workflow

1. **Analyze Issue**: 读取指定文件的指定行，理解代码上下文和问题类型
2. **Search Patterns**: 在库中搜索类似的文件，查看其他人如何处理相同类型的问题
3. **Propose Fix**: 根据搜索到的模式，提出具体的代码修正方案
4. **Apply Fix**: 修改代码以解决 codecheck 问题
5. **Verify Build**: 执行 build.sh 命令验证修正后的代码可以正常编译

## Environment

```bash
source /root/Ascend/cann-9.0.0/set_env.sh
```

## Build Command

```bash
bash build.sh --pkg --soc=ascend950 --vendor_name=custom --ops=current_ops -j16
```

## Capabilities

- file_read
- file_edit
- grep_search
- bash_execution
