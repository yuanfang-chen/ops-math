#!/usr/bin/env python3
"""
CANN 包管理工具
功能：下载、安装、验证 CANN 包
"""

import os
import sys
import argparse
import subprocess
import time
import shutil
from pathlib import Path
from typing import Optional

SCRIPT_DIR = Path(__file__).parent
DEFAULT_BASE_DIR = '/mnt/workspace/gitCode/xiechengxuan/ops-math'


class LogHandler:
    def __init__(self, log_file: str):
        self.log_file = log_file
        self.log_handle = open(log_file, 'w', encoding='utf-8')
    
    def write(self, msg: str, to_screen: bool = True):
        if msg.strip():
            self.log_handle.write(msg + '\n')
            self.log_handle.flush()
            if to_screen:
                print(msg)
    
    def close(self):
        self.log_handle.close()


class CANNManager:
    def __init__(self, base_dir: str, log_dir: Optional[str] = None):
        self.base_dir = Path(base_dir)
        self.log_dir = Path(log_dir) if log_dir else self.base_dir / 'logs'
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.downloads_dir = self.base_dir / 'downloads'
        self.install_path: Optional[Path] = None
        
    def _run_cmd(self, cmd: str, log_file: str, show_progress: bool = True, cwd: Optional[str] = None):
        """执行命令，日志保存到文件，屏幕显示进度"""
        full_log = self.log_dir / log_file
        work_dir = cwd or str(self.base_dir)
        
        with open(full_log, 'w') as f:
            proc = subprocess.Popen(
                cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, cwd=work_dir
            )
            
            stdout = proc.stdout
            if stdout:
                for line in stdout:
                    f.write(line)
                    if show_progress:
                        if '%%' in line or 'Building' in line or 'Built target' in line:
                            if '100%' in line or 'Built target' in line:
                                print(line.strip())
                        elif any(kw in line for kw in ['[INFO]', '[WARNING]', '[ERROR]', 'install success', 'SUCCESS']):
                            print(line.strip())
            
            proc.wait()
            
        return proc.returncode
    
    def _generate_headers(self, url: str) -> dict:
        """生成下载请求头"""
        return {
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9',
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Connection': 'keep-alive'
        }
    
    def download(self, url: str) -> bool:
        """下载 CANN 包（并行下载）"""
        print(f"\n[1/4] 下载 CANN 包...")
        print(f"URL: {url}")
        
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        
        pkg_names = [
            'Ascend-cann-950-ops_9.0.0_linux-aarch64.run',
            'Ascend-cann-toolkit_9.0.0_linux-aarch64.run'
        ]
        
        # 清理已有包，确保下载最新
        for pkg in pkg_names:
            pkg_path = self.downloads_dir / pkg
            if pkg_path.exists():
                print(f"  清理已有包: {pkg}")
                pkg_path.unlink()
        
        headers = self._generate_headers(url)
        headers_str = ' '.join([f"-H '{k}: {v}'" for k, v in headers.items()])
        
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        def download_pkg(pkg: str) -> tuple:
            pkg_path = self.downloads_dir / pkg
            
            full_url = f"{url}/{pkg}"
            cmd = f"curl -L -o {pkg_path} '{full_url}' {headers_str}"
            
            ret = subprocess.run(cmd, shell=True, cwd=str(self.downloads_dir)).returncode
            
            if ret == 0 and pkg_path.exists():
                size = pkg_path.stat().st_size / (1024*1024)
                return pkg, True, f"{pkg} ({size:.1f} MB)"
            return pkg, False, f"{pkg} 下载失败"
        
        print("  开始并行下载...")
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {executor.submit(download_pkg, pkg): pkg for pkg in pkg_names}
            for future in as_completed(futures):
                pkg, success, msg = future.result()
                if success:
                    print(f"  ✓ {msg}")
                else:
                    print(f"  [ERROR] {msg}")
                    return False
        
        print("  下载完成\n")
        return True
    
    def install(self, install_path: Optional[str] = None) -> bool:
        """安装 CANN 包"""
        print("[2/4] 安装 CANN 包...")
        
        if install_path:
            self.install_path = Path(install_path)
        else:
            timestamp = int(time.time())
            self.install_path = self.base_dir / f'cann{timestamp}'
        
        # 检查并清理已存在的安装目录
        if self.install_path.exists():
            print(f"  清理已有安装目录: {self.install_path}")
            import shutil
            shutil.rmtree(self.install_path)
        
        self.install_path.mkdir(parents=True, exist_ok=True)
        print(f"  安装路径: {self.install_path}")
        
        ops_pkg = self.downloads_dir / 'Ascend-cann-950-ops_9.0.0_linux-aarch64.run'
        toolkit_pkg = self.downloads_dir / 'Ascend-cann-toolkit_9.0.0_linux-aarch64.run'
        
        if not ops_pkg.exists() or not toolkit_pkg.exists():
            print("  [ERROR] 请先下载 CANN 包")
            return False
        
        for pkg in [ops_pkg, toolkit_pkg]:
            print(f"  安装 {pkg.name}...")
            cmd = f"chmod +x {pkg.name} && ./{pkg.name} --install --install-path={self.install_path} --quiet"
            
            ret = self._run_cmd(cmd, f"install_{pkg.stem}.log", cwd=str(self.downloads_dir))
            
            if ret == 0:
                print(f"  ✓ {pkg.name} 安装成功")
            else:
                print(f"  [ERROR] {pkg.name} 安装失败")
                return False
        
        print("  安装完成\n")
        return True
    
    def verify(self, soc: str = 'ascend950', ops: str = 'add_example') -> bool:
        """验证 CANN 功能"""
        print("[3/4] 验证 CANN 功能...")
        
        if not self.install_path:
            print("  [ERROR] 未安装 CANN")
            return False
        
        env_script = self.install_path / 'cann-9.0.0' / 'set_env.sh'
        if not env_script.exists():
            print(f"  [ERROR] 环境脚本不存在: {env_script}")
            return False
        
        print(f"  编译算子: {ops} (soc={soc})")
        
        cmd = f"""
source {env_script} && \
export LD_LIBRARY_PATH={self.install_path}/cann-9.0.0/opp/vendors/custom_math/op_api/lib:$LD_LIBRARY_PATH && \
bash build.sh --pkg --soc={soc} --ops={ops} -j16
"""
        ret = self._run_cmd(cmd, 'build.log', cwd=str(self.base_dir))
        
        if ret != 0:
            print("  [ERROR] 编译失败")
            return False
        print("  ✓ 编译成功")
        
        pkg_file = self.base_dir / 'build_out' / 'cann-ops-math-custom_linux-aarch64.run'
        if pkg_file.exists():
            print(f"  安装算子包...")
            cmd = f"source {env_script} && ./{pkg_file.name}"
            self._run_cmd(cmd, 'install_ops.log', cwd=str(self.base_dir / 'build_out'))
            print("  ✓ 算子包安装成功")
        
        print(f"  执行算子仿真...")
        cmd = f"""
source {env_script} && \
export LD_LIBRARY_PATH={self.install_path}/cann-9.0.0/opp/vendors/custom_math/op_api/lib:$LD_LIBRARY_PATH && \
bash build.sh --soc={soc} --run_example {ops} eager cust --vendor_name=custom
"""
        ret = self._run_cmd(cmd, 'run_example.log', cwd=str(self.base_dir))
        
        if ret != 0:
            print("  [ERROR] 仿真执行失败")
            return False
        
        run_log = self.log_dir / 'run_example.log'
        if run_log.exists():
            content = run_log.read_text()
            if '[SUCCESSED] cannsim record executed successfully!' in content:
                print("  ✓ 仿真执行成功")
                
                import re
                match = re.search(r'cannsim_\d+_test_aclnn', content)
                if match:
                    report_dir = self.base_dir / 'build' / match.group()
                    if report_dir.exists():
                        print(f"  报告目录: {report_dir}/report/")
                return True
            else:
                print("  [ERROR] 仿真未成功")
                return False
        
        return False
    
    def run(self, url: str, install_path: Optional[str] = None, soc: str = 'ascend950', ops: str = 'add_example') -> bool:
        """执行完整流程"""
        print("="*50)
        print("CANN 安装验证工具")
        print("="*50)
        
        if not self.download(url):
            return False
        
        if not self.install(install_path):
            return False
        
        if not self.verify(soc, ops):
            return False
        
        print("[4/4] 总结")
        print(f"  安装路径: {self.install_path}")
        print(f"  环境变量: source {self.install_path}/cann-9.0.0/set_env.sh")
        print(f"  日志目录: {self.log_dir}")
        print("\n✓ CANN 安装验证完成!")
        return True


def main():
    parser = argparse.ArgumentParser(description='CANN 包管理工具')
    parser.add_argument('--url', '-u', required=True, help='CANN 包下载地址')
    parser.add_argument('--install-path', '-i', help='安装路径 (默认: 自动生成)')
    parser.add_argument('--soc', '-s', default='ascend950', help='SOC 版本 (默认: ascend950)')
    parser.add_argument('--ops', '-o', default='add_example', help='验证用算子 (默认: add_example)')
    parser.add_argument('--base-dir', '-b', default=DEFAULT_BASE_DIR, help='工作目录')
    parser.add_argument('--log-dir', '-l', help='日志目录')
    parser.add_argument('--download-only', action='store_true', help='仅下载')
    parser.add_argument('--install-only', action='store_true', help='仅安装')
    parser.add_argument('--verify-only', action='store_true', help='仅验证')
    
    args = parser.parse_args()
    
    manager = CANNManager(args.base_dir, args.log_dir)
    
    if args.download_only:
        manager.download(args.url)
    elif args.install_only:
        manager.install(args.install_path)
    elif args.verify_only:
        env_path = args.install_path or args.base_dir
        manager.install_path = Path(env_path) if args.install_path else None
        manager.verify(args.soc, args.ops)
    else:
        manager.run(args.url, args.install_path, args.soc, args.ops)


if __name__ == '__main__':
    main()
