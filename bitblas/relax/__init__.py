# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

_DISABLED_LEGACY_EXPORTS = {
    "ApplyDefaultSchedule",
    "ApplyFastTuning",
}


def __getattr__(name):
    if name in _DISABLED_LEGACY_EXPORTS:
        raise NotImplementedError(
            f"{name} is part of the legacy Relax tuning path and is disabled "
            "during the modern TileLang migration."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
