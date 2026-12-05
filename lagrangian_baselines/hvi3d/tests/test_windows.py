"""Adjacent-frame draws retain the published order and TF3 epoch permutation."""

import pytest
import torch

from ..training.windows import training_window
from .helpers import make_canonical


@pytest.fixture
def canonical(tmp_path):
    return make_canonical(tmp_path)


def test_adjacent_frame_epoch_cursor_follows_tf3(canonical):
    root, keys, _, _ = canonical
    windows = [(key, frame) for key in keys for frame in range(2)]
    for epoch in range(2):
        order = torch.randperm(
            4, generator=torch.Generator().manual_seed(42 + epoch)
        ).tolist()
        assert [training_window(root, 42, epoch * 4 + i) for i in range(4)] == [
            windows[i] for i in order
        ]
