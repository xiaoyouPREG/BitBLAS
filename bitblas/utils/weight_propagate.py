# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
from typing import Any

import torch


def apply_transform_on_input(input: torch.Tensor, index_map: Any) -> torch.Tensor:
    raise NotImplementedError(
        "apply_transform_on_input used the legacy TVM build path and is disabled during "
        "the modern TileLang migration. Use the modern LadderPermutate operator instead."
    )
