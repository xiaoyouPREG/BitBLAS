from abc import ABC, abstractmethod
from typing import Any, Sequence


class CompiledKernel(ABC):
    """Abstract base class for compiled kernels."""

    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call the compiled kernel with the given arguments."""
        pass

    @abstractmethod
    def get_source(self) -> str:
        """Return the source code of the compiled kernel."""
        pass

    @abstractmethod
    def profile_latency(self, *args: Any) -> float:
        """Profile the latency of the compiled kernel with the given arguments."""
        pass

    @property
    @abstractmethod
    def native_artifact(self) -> Any:
        """Return the native artifact of the compiled kernel, 
        such as a JITKernal """
        pass


class KernelCompiler(ABC):
    """compile PrimFunc into a CompiledKernel"""

    @abstractmethod
    def compile(
        self,
        prim_func: Any,
        *,
        target: Any,
        output_indices: Sequence[int],
    ) -> CompiledKernel:
        """Compile the given PrimFunc into a CompiledKernel.

        Args:
            prim_func: The PrimFunc to compile.
            target: The target for compilation.
            output_indices: The indices of the outputs to be compiled.

        Returns:
            A CompiledKernel instance.
        """
        pass