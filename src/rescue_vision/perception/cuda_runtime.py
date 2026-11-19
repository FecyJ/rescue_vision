"""CUDA runtime calls shared by the TensorRT backends."""
from __future__ import annotations

import ctypes as c


class CudaRuntime:
    def __init__(self) -> None:
        self.lib = c.CDLL("libcudart.so.12")
        ptr, size, integer = c.c_void_p, c.c_size_t, c.c_int
        signatures = {
            "cudaSetDevice": [integer], "cudaStreamCreate": [c.POINTER(ptr)],
            "cudaMalloc": [c.POINTER(ptr), size], "cudaMallocHost": [c.POINTER(ptr), size],
            "cudaMemcpyAsync": [ptr, ptr, size, integer, ptr],
            "cudaStreamSynchronize": [ptr], "cudaStreamBeginCapture": [ptr, integer],
            "cudaStreamEndCapture": [ptr, c.POINTER(ptr)],
            "cudaGraphInstantiateWithFlags": [c.POINTER(ptr), ptr, c.c_ulonglong],
            "cudaGraphLaunch": [ptr, ptr], "cudaGraphExecDestroy": [ptr],
            "cudaGraphDestroy": [ptr], "cudaFree": [ptr], "cudaFreeHost": [ptr],
            "cudaStreamDestroy": [ptr],
        }
        for name, args in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = args, integer

    def call(self, name: str, *args: object) -> None:
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f"{name} failed with CUDA status {status}")
