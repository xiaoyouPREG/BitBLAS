# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
from .post_process import match_global_kernel, tensor_replace_dp4a, tensor_remove_make_int4, tensor_remove_make_int2  # noqa: F401
from .target_detector import get_all_nvidia_targets, auto_detect_nvidia_target  # noqa: F401

import subprocess
from bitblas.common import BITBLAS_DEFAULT_CACHE_PATH
import tvm
from tvm import IRModule

if hasattr(tvm, "tir"):
    from tvm.tir import PrimFunc
else:
    from tvm.tirx import PrimFunc

_TENSOR_ADAPTER_EXPORTS = {
    "tvm_tensor_to_torch",
    "lazy_tvm_tensor_to_torch",
    "lazy_torch_to_tvm_tensor",
}

_RTMOD_ANALYSIS_EXPORTS = {
    "get_annotated_device_mod",
}

_WEIGHT_PROPAGATE_EXPORTS = {
    "apply_transform_on_input",
}


def __getattr__(name):
    if name in _TENSOR_ADAPTER_EXPORTS:
        from . import tensor_adapter

        return getattr(tensor_adapter, name)
    if name in _RTMOD_ANALYSIS_EXPORTS:
        raise NotImplementedError(
            f"{name} is part of the legacy runtime-module analysis path and is disabled "
            "during the modern TileLang migration."
        )
    if name in _WEIGHT_PROPAGATE_EXPORTS:
        from . import weight_propagate

        return getattr(weight_propagate, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_commit_id():
    try:
        commit_id = (subprocess.check_output(["git", "rev-parse", "HEAD"]).strip().decode("utf-8"))
        return commit_id
    except subprocess.CalledProcessError as e:
        print(f"Error: {e.output}")
        return None


def get_default_cache_path():
    return BITBLAS_DEFAULT_CACHE_PATH


def retrieve_func_from_module(ir_module: IRModule) -> PrimFunc:
    if not isinstance(ir_module, IRModule):
        raise ValueError("Not supported type: ", type(ir_module))
    assert len(ir_module.get_global_vars()) == 1, (
        "The optimized module should only have one global variable for default schedule.")
    func = list(ir_module.functions.values())[0]
    return func
