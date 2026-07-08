# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Legacy TE/TIR implementation helpers.

Heavy helpers are loaded lazily so importing one implementation module does not
pull unrelated legacy TIRScript dependencies into the modern TileLang path.
"""

from importlib import import_module

_LAZY_EXPORTS = {
    "tir_interleave_weight": (".lop3_permutate_impl", "tir_interleave_weight"),
}


def __getattr__(name):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
