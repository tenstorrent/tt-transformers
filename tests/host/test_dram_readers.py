# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest

from tt_transformers.tensor_utils import dram_sharded_matmul_num_workers


@pytest.mark.host
@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (6144, 3),
        (4096, 2),
        (14336, 2),
        (14400, 1),
    ],
)
def test_p150_llama_dram_reader_search(n, expected):
    assert dram_sharded_matmul_num_workers(n, dram_banks=8) == expected
