# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
from importlib import import_module

_LAZY_EXPORTS = {
    "matmul_select_implementation": (
        ".matmul_impl",
        "select_implementation",
    ),
    "matmul_dequantize_select_implementation": (
        ".matmul_dequantize_impl",
        "select_implementation",
    ),
}


def __getattr__(name):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attribute_name = _LAZY_EXPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value


__all__ = list(_LAZY_EXPORTS)