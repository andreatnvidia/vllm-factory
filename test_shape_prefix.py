from __future__ import annotations

import pytest
import torch

from vllm_factory.pooling.shape_prefix import pack_shape_prefixed_tensor


def test_shape_prefix_preserves_bf16_payload_for_exact_shapes() -> None:
    scores = torch.zeros((255, 3, 3), dtype=torch.bfloat16)

    packed = pack_shape_prefixed_tensor(scores.shape, scores)

    assert packed.dtype == torch.bfloat16
    assert [int(item.item()) for item in packed[:3]] == [255, 3, 3]
    logits = packed[3:].reshape(1, 255, 3, 3)
    assert logits.shape == (1, 255, 3, 3)


def test_shape_prefix_rejects_inexact_bf16_shapes() -> None:
    scores = torch.zeros((285, 3, 3), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="not exactly representable"):
        pack_shape_prefixed_tensor(scores.shape, scores)


def test_shape_prefix_allows_large_exact_bf16_shapes() -> None:
    scores = torch.zeros((300, 3, 3), dtype=torch.bfloat16)

    packed = pack_shape_prefixed_tensor(scores.shape, scores)

    assert [int(item.item()) for item in packed[:3]] == [300, 3, 3]


def test_shape_prefix_keeps_float32_for_large_shapes() -> None:
    scores = torch.zeros((285, 3, 3), dtype=torch.float32)

    packed = pack_shape_prefixed_tensor(scores.shape, scores)

    assert packed.dtype == torch.float32
    assert [int(item.item()) for item in packed[:3]] == [285, 3, 3]
