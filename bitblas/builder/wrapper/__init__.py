# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

_LEGACY_EXPORTS = {
    "TIRWrapper",
    "TLWrapper",
}


def __getattr__(name):
    if name in _LEGACY_EXPORTS:
        raise NotImplementedError(
            f"{name} is part of the legacy TVM/TL wrapper path and is disabled "
            "during the modern TileLang migration."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
