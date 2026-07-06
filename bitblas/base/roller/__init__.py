# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Roller utilities with lazy public exports."""

from importlib import import_module


_EXPORTS = {
    "PrimFuncNode": (".node", "PrimFuncNode"),
    "NoRasterization": (".rasterization", "NoRasterization"),
    "Rasterization2DRow": (".rasterization", "Rasterization2DRow"),
    "Rasterization2DColumn": (".rasterization", "Rasterization2DColumn"),
    "Hint": (".hint", "Hint"),
    "DefaultPolicy": (".policy", "DefaultPolicy"),
    "TensorCorePolicy": (".policy", "TensorCorePolicy"),
    "TileDevice": ("..arch", "TileDevice"),
    "CUDA": ("..arch", "CUDA"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attribute_name = _EXPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attribute_name)

    # 缓存结果，后续访问不再重复导入。
    globals()[name] = value
    return value