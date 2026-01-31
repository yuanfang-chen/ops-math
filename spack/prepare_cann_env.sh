#!/bin/bash

# set -e  # 出现错误即退出

# 记录脚本路径
script_path="${BASH_SOURCE[0]}"
script_dir="$(cd "$(dirname "$script_path")" && pwd)"
develop_path="$script_dir/.."

# package名，一般为：cann-组件名
PACKAGE_NAME="cann-ops-math"
# spack安装目录
SPACK_INSTALL_DIR="$HOME"
# 创建spack env的名称, 建议以cann版本命名，方便快速切换开发调试环境，默认cann-8-5-0
ENV_NAME="cann-8-5-0"

# 远程repos.yaml路径
REPOS_YAML_DOWNLOAD_PATH="$script_dir/repos.yaml"

# cann spack package仓库地址
CANN_PACKAGES_REPO_URL="https://gitcode.com/opencann/cann-spack-package.git" # 待修改为开源仓

# 检查 Git 是否已安装
check_git() {
    if ! git --version > /dev/null 2>&1; then
        echo "Error: git is not installed, before use spack, please install git"
        echo "false"
        return
    fi
}

# 安装并激活 Spack
check_and_install_and_activate_spack() {
    local spack_dir="$SPACK_INSTALL_DIR/"
    local setup_script="$spack_dir/spack/share/spack/setup-env.sh"
    echo $setup_script
    if [ ! -f "$setup_script" ]; then
        echo "Cloning Spack..."
        cd "$SPACK_INSTALL_DIR"
        if [ ! -d "$SPACK_INSTALL_DIR/spack" ]; then
            git clone https://gitcode.com/GitHub_Trending/sp/spack.git -b v1.1.0 --depth=2
        fi
    fi

    echo "Activating Spack environment..."
    . "$setup_script"
    if ! (spack --version & spack repo list) > /dev/null 2>&1; then
        echo "Error: spack install error"
        return 1 2>/dev/null || exit 1
    fi
}

# 创建 Spack 环境并激活
create_spack_env_and_activate() {
    local spack_dir="$SPACK_INSTALL_DIR/spack"
    local env_name="$ENV_NAME"
    local dir_environment="$spack_dir/var/spack/environments/$env_name"

    if [ ! -d "$dir_environment" ]; then
        spack env create "$env_name"
	    rm -rf "$dir_environment/spack.yaml"
        mv "$script_dir/spack.yaml" "$dir_environment"
    else
        echo "$dir_environment is already existed"
    fi

    spack env activate "$env_name"
    # 更新依赖信息，生成spack.lock文件
    echo "start to create spack.lock"
    #spack external find 版本不匹配会导致构建失败,比如dos2unix会因为gettext失败
    spack compiler find
}

add_user_spack_config(){
    CURRENT_USER=$(whoami)
    if [ "$CURRENT_USER" = "root" ]; then
        # 管理员路径（例如全局共享目录）
        local SPACK_PACKAGES_INSTALL_DIR="/opt/spack"
    else
        # 普通用户路径（例如用户家目录下的特定位置）
        local SPACK_PACKAGES_INSTALL_DIR="$HOME/.spack"
    fi
    spack config --scope user add "config:install_tree:root:$SPACK_PACKAGES_INSTALL_DIR"
}


# 把 repos.yaml 拷贝到 ~/.spack 目录
copy_spack_repos_yaml() {
    cd ~/.spack

    if [ -f repos.yaml ]; then
        echo "Info: repos.yaml existed, jump it"
        return
    fi

    cp "$script_dir/repo.yaml" .

    if ! spack repo list > /dev/null 2>&1; then
        echo "Error: config huawei spack repo success"
        return 1 2>/dev/null || exit 1
    fi
}

# 先配置仓库密钥
download_cann_repo() {
    cd $SPACK_INSTALL_DIR
    if [ ! -d cann-spack-package ]; then
      # 临时使用私仓，只有权限用户才可clone
      git clone --depth=1 $CANN_PACKAGES_REPO_URL || {
          echo "Error: spack download cann-packages-repo failed"
          return 1 2>/dev/null || exit 1
      }
    fi

    if spack repo list | grep -q "myspack"; then
      echo "cann-spack-package is existed"
      return
    fi
    spack repo add "$SPACK_INSTALL_DIR/cann-spack-package"
}


# 添加spack_env.sh到.bashrc中
add_spack_env_to_bashrc(){
    target_line="source $SPACK_INSTALL_DIR/spack/share/spack/setup-env.sh"
    # 检查语句是否已存在
    if ! grep -qF "$target_line" ~/.bashrc; then
        # 如果不存在则追加语句
        echo "$target_line" >> ~/.bashrc
        echo "已添加spack环境配置到~/.bashrc"
    else
        echo "spack环境配置已存在，无需添加"
    fi
    echo "The spack has been installed to $SPACK_INSTALL_DIR ."
    source $HOME/.bashrc
}

# 安装所有依赖
install_depends_on(){
    spack concretize -f
    spack install
    spack add cann-ops-math+pkg+jit
    spack concretize -f
}

# 将本地代码仓设置为开发分支并将ops-math加入环境
pull_develop_branch_local(){
    spack develop -p $develop_path "$PACKAGE_NAME"
    spack add cann-ops-math+pkg+jit
    spack concretize -f
}

# 卸载spack，清理环境
environment_clean() {
    rm -rf ~/.spack
    rm -rf "$SPACK_INSTALL_DIR/spack"
    rm -rf "$SPACK_INSTALL_DIR/spack-repo"
    rm -rf "$SPACK_INSTALL_DIR/spack-packages-develop"
    rm -rf "$SPACK_INSTALL_DIR/cann-spack-package"
    ls -al $SPACK_INSTALL_DIR
    sed -i "\|^source $SPACK_INSTALL_DIR/spack/share/spack/setup-env.sh$|d" ~/.bashrc
}

if [ "$1" = "clean" ]; then
    environment_clean
    return 0 2>/dev/null || exit 0
fi

# 主逻辑函数
main() {
    check_git
    check_and_install_and_activate_spack
    copy_spack_repos_yaml
    download_cann_repo
    add_user_spack_config
    create_spack_env_and_activate
    add_spack_env_to_bashrc
    install_depends_on
    pull_develop_branch_local
}

main
