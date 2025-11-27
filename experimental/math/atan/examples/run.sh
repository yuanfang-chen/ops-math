if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    _ASCEND_INSTALL_PATH="/usr/local/Ascend/latest"
fi

source ${_ASCEND_INSTALL_PATH}/bin/setenv.bash


# 3. 设置自定义算子库路径
#    修改 <your_vendor> 为你的 vendors 子目录名
TARGET_SUBDIR="custom_math"
CUSTOM_LIB_DIR="${_ASCEND_INSTALL_PATH}/opp/vendors/${TARGET_SUBDIR}/op_api/lib"
OPAPI_LIB_DIR="${_ASCEND_INSTALL_PATH}/aarch64-linux/lib64"
export LD_LIBRARY_PATH="${CUSTOM_LIB_DIR}:${OPAPI_LIB_DIR}:${LD_LIBRARY_PATH}"
echo "[INFO] LD_LIBRARY_PATH set to:"
echo "       $LD_LIBRARY_PATH"

rm -rf build
mkdir -p build 
cd build
cmake ../ -DCMAKE_CXX_COMPILER=g++ -DCMAKE_SKIP_RPATH=TRUE
make
cd bin
./test_aclnn_atan            # 替换为实际算子可执行文件名