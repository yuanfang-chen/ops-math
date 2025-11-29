import os
import logging
import subprocess
import argparse
from utils import script

logger = logging.getLogger(__name__)
def run(options, cmd, type):
    cmd.append(type)
    soc_version = script.parse_option_value("soc_version") or "Ascend310"
    # 对构建选项做去重处理
    unique_build_ops = list(dict.fromkeys(options))
    cmd += unique_build_ops
    logger.info(f"正在执行 %s", " ".join(cmd))
    if type == "simulator":
        ASCEND_HOME_PATH=os.environ.get('ASCEND_HOME_PATH')
        if not ASCEND_HOME_PATH:
            logger.error("ASCEND_HOME_PATH未设置，请检查是否正确安装算子工具链，并执行过source set_env.sh")
            return
        simulator_lib_path = os.path.join(ASCEND_HOME_PATH, 'tools', 'simulator', soc_version, 'lib')
        os.environ['LD_LIBRARY_PATH'] = simulator_lib_path + os.pathsep + os.environ.get('LD_LIBRARY_PATH', '')
    try:
        result = subprocess.run(cmd, capture_output=False, text=True)
        if result.returncode != 0:
            logger.error(f"执行%s 失败，请查看日志\n", " ".join(cmd))
            return
    except Exception as e:
        logger.error(f"执行 %s 失败： {e}", " ".join(cmd))
        return
