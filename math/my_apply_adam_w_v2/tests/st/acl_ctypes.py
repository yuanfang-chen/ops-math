"""
ACL Ctypes 封装：使用 Python ctypes 直接调用 C++ 实现 NPU 测试

该模块提供了使用 ctypes 调用 ACL API 和自定义算子的功能，
用于替代 torch_npu 进行真实的 NPU 测试。
"""
import ctypes
import numpy as np
from typing import Optional, Tuple, List, Any

ACL_SUCCESS = 0

ACL_FLOAT = 0
ACL_HALF = 1
ACL_INT32 = 2
ACL_INT64 = 3
ACL_BOOL = 4

ACL_FORMAT_ND = 0
ACL_FORMAT_NCHW = 1
ACL_FORMAT_NHWC = 2
ACL_FORMAT_ND_SHAPE = 3

ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2

ACL_MEM_MALLOC_HUGE_FIRST = 0


class ACLLibrary:
    """ACL 库加载器"""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._initialized = True
        self._acl_lib = None
        self._cust_op_lib = None
        self._load_libraries()
    
    def _load_libraries(self):
        """加载 ACL 和自定义算子库"""
        import os
        
        acl_lib_path = "/home/developer/Ascend/cann-9.0.0/lib64/libacl_rt.so"
        nnopbase_lib_path = "/home/developer/Ascend/cann-9.0.0/lib64/libnnopbase.so"
        cust_op_lib_path = "/mnt/workspace/gitCode/ascendc-agent/examples/operator-develop-agents/ops-math/build/libcust_opapi.so"
        
        if not os.path.exists(acl_lib_path):
            raise FileNotFoundError(f"ACL library not found: {acl_lib_path}")
        
        if not os.path.exists(cust_op_lib_path):
            raise FileNotFoundError(f"Custom operator library not found: {cust_op_lib_path}")
        
        self._acl_lib = ctypes.CDLL(acl_lib_path, mode=ctypes.RTLD_GLOBAL)
        
        if os.path.exists(nnopbase_lib_path):
            self._nnopbase_lib = ctypes.CDLL(nnopbase_lib_path, mode=ctypes.RTLD_GLOBAL)
        else:
            self._nnopbase_lib = None
        
        self._cust_op_lib = ctypes.CDLL(cust_op_lib_path, mode=ctypes.RTLD_GLOBAL)
        
        self._setup_function_signatures()
    
    def _setup_function_signatures(self):
        """设置函数签名"""
        acl = self._acl_lib
        
        acl.aclInit.argtypes = [ctypes.c_char_p]
        acl.aclInit.restype = ctypes.c_int32
        
        acl.aclFinalize.argtypes = []
        acl.aclFinalize.restype = ctypes.c_int32
        
        acl.aclrtSetDevice.argtypes = [ctypes.c_int32]
        acl.aclrtSetDevice.restype = ctypes.c_int32
        
        acl.aclrtGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int32)]
        acl.aclrtGetDevice.restype = ctypes.c_int32
        
        acl.aclrtResetDevice.argtypes = [ctypes.c_int32]
        acl.aclrtResetDevice.restype = ctypes.c_int32
        
        acl.aclrtCreateStream.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        acl.aclrtCreateStream.restype = ctypes.c_int32
        
        acl.aclrtDestroyStream.argtypes = [ctypes.c_void_p]
        acl.aclrtDestroyStream.restype = ctypes.c_int32
        
        acl.aclrtSynchronizeStream.argtypes = [ctypes.c_void_p]
        acl.aclrtSynchronizeStream.restype = ctypes.c_int32
        
        acl.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64, ctypes.c_int32]
        acl.aclrtMalloc.restype = ctypes.c_int32
        
        acl.aclrtFree.argtypes = [ctypes.c_void_p]
        acl.aclrtFree.restype = ctypes.c_int32
        
        acl.aclrtMemcpy.argtypes = [
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_int32
        ]
        acl.aclrtMemcpy.restype = ctypes.c_int32
        
        acl.aclGetRecentErrMsg.argtypes = []
        acl.aclGetRecentErrMsg.restype = ctypes.c_char_p
        
        if self._nnopbase_lib is not None:
            nn = self._nnopbase_lib
            nn.aclCreateTensor.argtypes = [
                ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64,
                ctypes.c_int32, ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int64, ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64,
                ctypes.c_void_p
            ]
            nn.aclCreateTensor.restype = ctypes.c_void_p
            
            nn.aclDestroyTensor.argtypes = [ctypes.c_void_p]
            nn.aclDestroyTensor.restype = ctypes.c_int32
        
        cust = self._cust_op_lib
        
        cust.aclnnMyApplyAdamWV2GetWorkspaceSize.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_bool, ctypes.c_bool,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_void_p)
        ]
        cust.aclnnMyApplyAdamWV2GetWorkspaceSize.restype = ctypes.c_int32
        
        cust.aclnnMyApplyAdamWV2.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p
        ]
        cust.aclnnMyApplyAdamWV2.restype = ctypes.c_int32
    
    @property
    def acl(self):
        return self._acl_lib
    
    @property
    def cust_op(self):
        return self._cust_op_lib


_acl_lib = None


def get_acl_library() -> ACLLibrary:
    """获取 ACL 库单例"""
    global _acl_lib
    if _acl_lib is None:
        _acl_lib = ACLLibrary()
    return _acl_lib


class ACLContext:
    """ACL 上下文管理器"""
    
    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self.stream = None
        self.lib = get_acl_library()
    
    def __enter__(self):
        ret = self.lib.acl.aclInit(None)
        if ret != ACL_SUCCESS:
            raise RuntimeError(f"aclInit failed: {ret}")
        
        ret = self.lib.acl.aclrtSetDevice(self.device_id)
        if ret != ACL_SUCCESS:
            raise RuntimeError(f"aclrtSetDevice failed: {ret}")
        
        self.stream = ctypes.c_void_p()
        ret = self.lib.acl.aclrtCreateStream(ctypes.byref(self.stream))
        if ret != ACL_SUCCESS:
            raise RuntimeError(f"aclrtCreateStream failed: {ret}")
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.stream is not None:
            self.lib.acl.aclrtDestroyStream(self.stream)
        
        self.lib.acl.aclrtResetDevice(self.device_id)
        self.lib.acl.aclFinalize()
        
        return False
    
    def synchronize(self):
        """同步流"""
        ret = self.lib.acl.aclrtSynchronizeStream(self.stream)
        if ret != ACL_SUCCESS:
            raise RuntimeError(f"aclrtSynchronizeStream failed: {ret}")


class ACLTensor:
    """ACL Tensor 封装"""
    
    def __init__(self, data: np.ndarray, ctx: ACLContext, name: str = "tensor"):
        self.ctx = ctx
        self.name = name
        self.shape = data.shape
        self.dtype = data.dtype
        
        if data.dtype == np.float32:
            self.acl_dtype = ACL_FLOAT
            self.elem_size = 4
        elif data.dtype == np.float16:
            self.acl_dtype = ACL_HALF
            self.elem_size = 2
        elif data.dtype == np.int32:
            self.acl_dtype = ACL_INT32
            self.elem_size = 4
        elif data.dtype == np.int64:
            self.acl_dtype = ACL_INT64
            self.elem_size = 8
        else:
            raise ValueError(f"Unsupported dtype: {data.dtype}")
        
        self.size = np.prod(self.shape) * self.elem_size
        
        self.device_ptr = ctypes.c_void_p()
        ret = ctx.lib.acl.aclrtMalloc(
            ctypes.byref(self.device_ptr),
            self.size,
            ACL_MEM_MALLOC_HUGE_FIRST
        )
        if ret != ACL_SUCCESS:
            raise RuntimeError(f"aclrtMalloc failed: {ret}")
        
        host_data = np.ascontiguousarray(data.flatten())
        ret = ctx.lib.acl.aclrtMemcpy(
            self.device_ptr,
            self.size,
            host_data.ctypes.data_as(ctypes.c_void_p),
            self.size,
            ACL_MEMCPY_HOST_TO_DEVICE
        )
        if ret != ACL_SUCCESS:
            raise RuntimeError(f"aclrtMemcpy H2D failed: {ret}")
        
        strides = self._compute_strides()
        
        if ctx.lib._nnopbase_lib is not None:
            self.tensor = ctx.lib._nnopbase_lib.aclCreateTensor(
                (ctypes.c_int64 * len(self.shape))(*self.shape),
                len(self.shape),
                self.acl_dtype,
                (ctypes.c_int64 * len(strides))(*strides),
                0,
                ACL_FORMAT_ND,
                (ctypes.c_int64 * len(self.shape))(*self.shape),
                len(self.shape),
                self.device_ptr
            )
        else:
            raise RuntimeError("aclCreateTensor not available")
        
        if not self.tensor:
            raise RuntimeError("aclCreateTensor failed")
    
    def _compute_strides(self) -> List[int]:
        """计算 stride"""
        strides = []
        stride = 1
        for dim in reversed(self.shape):
            strides.insert(0, stride)
            stride *= dim
        return strides
    
    def copy_to_host(self) -> np.ndarray:
        """从设备复制数据到主机"""
        host_data = np.zeros(np.prod(self.shape), dtype=self.dtype)
        ret = self.ctx.lib.acl.aclrtMemcpy(
            host_data.ctypes.data_as(ctypes.c_void_p),
            self.size,
            self.device_ptr,
            self.size,
            ACL_MEMCPY_DEVICE_TO_HOST
        )
        if ret != ACL_SUCCESS:
            raise RuntimeError(f"aclrtMemcpy D2H failed: {ret}")
        
        return host_data.reshape(self.shape)
    
    def destroy(self):
        """销毁 Tensor"""
        if self.tensor:
            if self.ctx.lib._nnopbase_lib is not None:
                self.ctx.lib._nnopbase_lib.aclDestroyTensor(self.tensor)
            else:
                raise RuntimeError("aclDestroyTensor not available")
            self.tensor = None
        
        if self.device_ptr.value:
            self.ctx.lib.acl.aclrtFree(self.device_ptr)
            self.device_ptr = None


def apply_adam_w_ctypes(
    var: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    grad: np.ndarray,
    step: np.ndarray,
    lr: float,
    beta1: float,
    beta2: float,
    weight_decay: float,
    epsilon: float,
    amsgrad: bool,
    maximize: bool,
    max_grad_norm: Optional[np.ndarray] = None,
    device_id: int = 0
) -> dict:
    """
    使用 ctypes 调用自定义算子实现 AdamW 更新
    
    参数:
        var: 参数
        m: 一阶动量
        v: 二阶动量
        grad: 梯度
        step: 步数
        lr: 学习率
        beta1: 一阶动量衰减
        beta2: 二阶动量衰减
        weight_decay: 权重衰减
        epsilon: 数值稳定性常数
        amsgrad: 是否使用 AMSGrad
        maximize: 是否最大化
        max_grad_norm: 最大梯度范数 (AMSGrad 使用)
        device_id: 设备 ID
    
    返回:
        更新后的 var, m, v, max_grad_norm
    """
    lib = get_acl_library()
    
    with ACLContext(device_id) as ctx:
        var_tensor = ACLTensor(var.astype(np.float32), ctx, "var")
        m_tensor = ACLTensor(m.astype(np.float32), ctx, "m")
        v_tensor = ACLTensor(v.astype(np.float32), ctx, "v")
        grad_tensor = ACLTensor(grad.astype(np.float32), ctx, "grad")
        step_tensor = ACLTensor(step.astype(np.float32), ctx, "step")
        
        max_grad_norm_tensor = None
        if amsgrad and max_grad_norm is not None:
            max_grad_norm_tensor = ACLTensor(max_grad_norm.astype(np.float32), ctx, "max_grad_norm")
        
        workspace_size = ctypes.c_uint64(0)
        executor = ctypes.c_void_p()
        
        max_grad_norm_ptr = ctypes.c_void_p() if max_grad_norm_tensor is None else max_grad_norm_tensor.tensor
        
        ret = lib.cust_op.aclnnMyApplyAdamWV2GetWorkspaceSize(
            var_tensor.tensor,
            m_tensor.tensor,
            v_tensor.tensor,
            max_grad_norm_ptr,
            grad_tensor.tensor,
            step_tensor.tensor,
            lr, beta1, beta2, weight_decay, epsilon,
            amsgrad, maximize,
            ctypes.byref(workspace_size),
            ctypes.byref(executor)
        )
        
        if ret != ACL_SUCCESS:
            error_msg = lib.acl.aclGetRecentErrMsg()
            raise RuntimeError(f"aclnnMyApplyAdamWV2GetWorkspaceSize failed: {ret}, error: {error_msg}")
        
        workspace_ptr = None
        if workspace_size.value > 0:
            workspace_ptr = ctypes.c_void_p()
            ret = lib.acl.aclrtMalloc(
                ctypes.byref(workspace_ptr),
                workspace_size.value,
                ACL_MEM_MALLOC_HUGE_FIRST
            )
            if ret != ACL_SUCCESS:
                raise RuntimeError(f"aclrtMalloc workspace failed: {ret}")
        
        ret = lib.cust_op.aclnnMyApplyAdamWV2(
            workspace_ptr,
            workspace_size.value,
            executor,
            ctx.stream
        )
        
        if ret != ACL_SUCCESS:
            error_msg = lib.acl.aclGetRecentErrMsg()
            raise RuntimeError(f"aclnnMyApplyAdamWV2 failed: {ret}, error: {error_msg}")
        
        ctx.synchronize()
        
        result = {
            'var': var_tensor.copy_to_host(),
            'm': m_tensor.copy_to_host(),
            'v': v_tensor.copy_to_host(),
        }
        
        if max_grad_norm_tensor is not None:
            result['max_grad_norm'] = max_grad_norm_tensor.copy_to_host()
        
        var_tensor.destroy()
        m_tensor.destroy()
        v_tensor.destroy()
        grad_tensor.destroy()
        step_tensor.destroy()
        
        if max_grad_norm_tensor is not None:
            max_grad_norm_tensor.destroy()
        
        if workspace_ptr is not None:
            lib.acl.aclrtFree(workspace_ptr)
        
        return result
