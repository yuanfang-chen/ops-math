import subprocess
import re
import logging

logger = logging.getLogger(__name__)

# 获取工具执行-h时得到的帮助内容
def get_tools_help(toolName) -> str:
    help = ""
    try:
        result = subprocess.run(toolName+["-h"], capture_output=True, text=True, timeout=100)
        if result.returncode == 0:
            # 将帮助信息中的时间信息清除，只保留帮助信息本身
            help = re.sub(r'\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] ', '', result.stdout.strip())
            # 将帮助信息中的"bash build.sh"或者"./build.sh"替换为"python devkit.py build"
            help = re.sub(r'(bash\s+|\.\/)?build\.sh', 'python devkit.py build', help)
            return help
        else:
            logger.info(f"无法获取 %s 的详细帮助信息: \n{result.stderr.strip()}", " ".join(toolName))
            return help
    except Exception as e:
        logger.info(f"执行 %s -h 失败： {e}", " ".join(toolName))
        return help

# 重新help的显示逻辑
def get_help(toolName, topHelpInfo):
    # 获取工具本身的帮助内容
    help = get_tools_help(toolName)

    #构造自定义帮助文本
    custom_help = f"""
    {topHelpInfo}
    {help}
    """
    return custom_help
