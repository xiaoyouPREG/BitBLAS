# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
from importlib import import_module

from .operator import Operator, OperatorConfig  # noqa: F401
from .general_matmul import Matmul, MatmulConfig  # noqa: F401


_LAZY_EXPORTS = {
    "LadderPermutate": (".ladder_permutate", "LadderPermutate"),
    "LadderPermutateConfig": (".ladder_permutate", "LadderPermutateConfig"),
    "LOP3Permutate": (".lop3_permutate", "LOP3Permutate"),
    "LOP3PermutateConfig": (".lop3_permutate", "LOP3PermutateConfig"),
    "QuantCompress": (".quant_compress", "QuantCompress"),
    "QuantCompressConfig": (".quant_compress", "QuantCompressConfig"),
}

__all__ = [
    "Operator",
    "OperatorConfig",
    "Matmul",
    "MatmulConfig",
    *_LAZY_EXPORTS,
]


def __getattr__(name):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attribute_name = _LAZY_EXPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value
