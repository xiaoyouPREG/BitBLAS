from .base import CompiledKernel, KernelCompiler

class ModernTileLangCompiledKernel(CompiledKernel):
    def __init__(self, kernel):
        self._kernel = kernel

    def __call__(self, *args):
        return self._kernel(*args)

    def get_source(self) -> str:
        return self._kernel.get_kernel_source()

    def profile_latency(self, *args) -> float:
        raise NotImplementedError

    @property
    def native_artifact(self):
        return self._kernel

class ModernTileLangKernelCompiler(KernelCompiler):
    def compile(
        self,
        prim_func,
        *,
        target,
        output_indices,
    ) -> CompiledKernel:
        import tilelang

        kernel = tilelang.compile(
            prim_func,
            target=target,
            out_idx=list(output_indices),
        )
        return ModernTileLangCompiledKernel(kernel)
    