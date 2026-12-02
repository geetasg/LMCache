# SPDX-License-Identifier: Apache-2.0
"""Tests for ``KVFormatSpec.block_addressing``.

For each per-layer format, the addressing must give the address of each
block of each plane, as the tensor holds it, and the block must be
contiguous. The tests use CPU tensors and compare with ``data_ptr()`` of the
torch views.
"""

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.kv_format import PagedBlockAddressing, get_spec
from lmcache.v1.common.utils import get_block_addressing
import lmcache.lmcache_native as lmcache_native

F = lmcache_native.EngineKVFormat
NB, BS, NH, HS = 6, 4, 2, 8


def _layers(shape: tuple[int, ...], n: int = 2) -> list[torch.Tensor]:
    torch.manual_seed(42)
    return [torch.randn(shape, dtype=torch.bfloat16) for _ in range(n)]


@pytest.mark.parametrize(
    "fmt, shape, block_view",
    [
        # [2, NB, BS, NH, HS] and [2, NB, NH, BS, HS]: K and V are two planes.
        (F.NL_X_TWO_NB_BS_NH_HS, (2, NB, BS, NH, HS), lambda t, p, b: t[p, b]),
        (F.NL_X_TWO_NB_NH_BS_HS, (2, NB, NH, BS, HS), lambda t, p, b: t[p, b]),
        # [NB, 2, BS, NH, HS]: the planes are inside each block.
        (F.NL_X_NB_TWO_BS_NH_HS, (NB, 2, BS, NH, HS), lambda t, p, b: t[b, p]),
        # MLA [NB, BS, HS]: one latent plane.
        (F.NL_X_NB_BS_HS, (NB, BS, HS), lambda t, p, b: t[b]),
    ],
)
def test_addressing_matches_the_tensor(fmt, shape, block_view):
    layers = _layers(shape)
    addressing = get_block_addressing(layers, fmt, 1)
    assert isinstance(addressing, PagedBlockAddressing)
    assert addressing.num_blocks == NB
    planes = len(addressing.plane_bases)
    assert planes == (1 if fmt == F.NL_X_NB_BS_HS else 2)
    for plane in range(planes):
        for block in range(NB):
            view = block_view(layers[1], plane, block)
            assert view.is_contiguous()
            assert addressing.block_address(plane, block) == view.data_ptr()
            assert addressing.block_bytes == view.numel() * view.element_size()


def test_addressing_honors_dim0_padding():
    # Each block of a [NB, BS, HS] MLA layer is padded to 2 * BS rows.
    padded = torch.zeros(NB, 2 * BS, HS, dtype=torch.bfloat16)
    layer = padded[:, :BS]
    addressing = get_spec([layer], F.NL_X_NB_BS_HS).block_addressing(0)
    assert addressing.block_stride == 2 * BS * HS * 2
    assert addressing.block_bytes == BS * HS * 2


def test_block_out_of_range_is_refused():
    addressing = get_block_addressing(_layers((NB, BS, HS)), F.NL_X_NB_BS_HS, 0)
    with pytest.raises(IndexError):
        addressing.block_address(0, NB)


def test_a_non_contiguous_block_is_refused():
    # The head axis of this view has a stride of 2: a block is not one run.
    wide = torch.zeros(2, NB, BS, 2 * NH, HS, dtype=torch.bfloat16)
    layer = wide[:, :, :, ::2]
    with pytest.raises(ValueError, match="not contiguous"):
        get_block_addressing([layer], F.NL_X_TWO_NB_BS_NH_HS, 0)


def test_a_cross_layer_format_has_no_per_layer_addressing():
    fused = torch.zeros(NB, 2, 2, BS, NH, HS, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="no per-layer block addressing"):
        get_block_addressing(fused, F.NB_NL_TWO_BS_NH_HS, 0)
