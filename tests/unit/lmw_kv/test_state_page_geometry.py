"""Where a state (Mamba / GDN) layer's block lives in vLLM's cache buffer.

Upstream vLLM hands a state layer its conv and ssm tensors back to back in a page, one page
per block. Builds with a block-major layout hand one packed tensor whose blocks sit a whole
row of layers apart (Qwen4: 6266880 bytes) and whose state is smaller than the padded page
(536576 of 557056). Taking the page as the block stride saved and restored the wrong bytes,
which made the model write nonsense after every restore.
"""

from __future__ import annotations

import pytest

from lmw_kv.connector_logic import state_page_geometry


def test_a_block_major_packed_state_uses_its_own_stride_and_bytes() -> None:
    assert state_page_geometry(6266880, [536576], 557056) == (6266880, 536576)


def test_a_packed_state_never_copies_past_the_page() -> None:
    assert state_page_geometry(6266880, [600000], 557056) == (6266880, 557056)


def test_upstream_conv_and_ssm_parts_share_one_page_per_block() -> None:
    assert state_page_geometry(557056, [4096, 552960], 557056) == (557056, 557056)


@pytest.mark.parametrize(
    ("stride", "parts", "page"),
    [(0, [10], 10), (10, [], 10), (10, [10], 0), (100, [200], 300)],
)
def test_impossible_geometry_is_refused(stride: int, parts: list[int], page: int) -> None:
    with pytest.raises(ValueError):
        state_page_geometry(stride, parts, page)
