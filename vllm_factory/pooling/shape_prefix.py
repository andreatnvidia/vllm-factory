"""Utilities for shape-prefixed pooling payloads."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def _is_exact_integer(value: int, precision_bits: int) -> bool:
    magnitude = abs(value)
    shift = max(0, magnitude.bit_length() - precision_bits)
    return magnitude % (1 << shift) == 0


def pack_shape_prefixed_tensor(shape: Sequence[int], *payloads: torch.Tensor) -> torch.Tensor:
    """Pack shape metadata without changing the payload dtype.

    This experimental path rejects shapes that the payload dtype cannot
    represent exactly.
    """

    device = payloads[0].device if payloads else None
    dtype = payloads[0].dtype if payloads else torch.float32
    precision_bits = {
        torch.bfloat16: 8,
        torch.float16: 11,
        torch.float32: 24,
        torch.float64: 53,
    }.get(dtype)
    values = [int(item) for item in shape]
    if precision_bits is not None and any(
        not _is_exact_integer(item, precision_bits) for item in values
    ):
        raise ValueError(f"shape metadata is not exactly representable as {dtype}")

    prefix = torch.tensor(values, device=device, dtype=dtype)
    flattened = [payload.reshape(-1).to(dtype=dtype) for payload in payloads]
    return torch.cat([prefix, *flattened]) if flattened else prefix
