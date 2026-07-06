# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""TileLang helpers with lazy public exports."""

from importlib import import_module


_EXPORTS = {
    "mma_store_index_map": (".utils", "mma_store_index_map"),
    "get_ldmatrix_offset": (".utils", "get_ldmatrix_offset"),
    "TensorCoreIntrinEmitter": (
        ".mma_macro_generator",
        "TensorCoreIntrinEmitter",
    ),
    "TensorCoreIntrinEmitterWithLadderTransform": (
        ".mma_macro_generator",
        "TensorCoreIntrinEmitterWithLadderTransform",
    ),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attribute_name = _EXPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attribute_name)

    globals()[name] = value
    return value