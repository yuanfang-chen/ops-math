export DDK_PATH=${ASCEND_TOOLKIT_HOME}
export NPU_HOST_LIB=${ASCEND_TOOLKIT_HOME}/$(arch)-linux/devlib
msopst run -i tbe_test.json -soc Ascend910B3 -out output