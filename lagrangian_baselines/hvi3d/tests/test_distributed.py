"""Three real Gloo ranks against an independent equal-sample SGD reference."""

import os
import socket
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp
from physicsnemo.distributed import DistributedManager

from ..config import TrainConfig
from ..graph.radius import make_graph
from ..runtime import distributed
from ..task import loss_from_outputs
from ..training import loop
from ..training.sample import LocalBatch


class LinearModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(18, 16)

    def forward(self, nodes, edges, graph):
        return self.linear(nodes)


def batch_for_draw(draw):
    generator = torch.Generator().manual_seed(100 + draw)
    count = 1 + draw % 5
    graph = make_graph(torch.empty((2, 0), dtype=torch.int64), count)
    return LocalBatch(
        graph,
        torch.randn(count, 18, generator=generator),
        torch.empty(0, 4),
        torch.arange(count),
        torch.randn(count, 16, generator=generator),
        {"draw": draw, "supervised_nodes": count},
        "fp32",
    )


def _worker(rank, port, directory, accumulation):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE="3",
        RANK=str(rank),
        LOCAL_RANK=str(rank),
    )
    torch.set_num_threads(1)
    owned = distributed.initialize("cpu")
    try:
        manager = DistributedManager()
        assert (manager.rank, manager.local_rank, manager.world_size) == (rank, rank, 3)
        assert manager.device.type == "cpu"
        torch.manual_seed(87)
        model = distributed.wrap(LinearModel(), "cpu")
        cfg = replace(
            TrainConfig(data_root="unused", normalization_path="unused"),
            precision="fp32",
            accumulation_steps=accumulation,
            clip_grad_norm=100.0,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        loop.training_window = lambda root, seed, draw: ("case", 0)
        loop.prepare_sample = lambda source, task, key, config, device, **kwargs: (
            batch_for_draw(key[2])
        )
        record = loop.train_update(model, optimizer, None, None, cfg, 0, "cpu")
        torch.save(
            {"state": distributed.unwrap(model).state_dict(), "record": record},
            Path(directory) / f"rank{rank}.pt",
        )
        with pytest.raises(RuntimeError, match="injected primary failure"):
            distributed.primary_call(
                lambda: (_ for _ in ()).throw(RuntimeError("injected primary failure"))
            )
    finally:
        distributed.close(owned)
    assert not DistributedManager.is_initialized()
    assert not torch.distributed.is_initialized()


@pytest.mark.parametrize("accumulation", [1, 2])
def test_ddp_equal_sample_weight_and_no_sync(tmp_path, accumulation):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(port, str(tmp_path), accumulation), nprocs=3, join=True)
    torch.manual_seed(87)
    expected = LinearModel()
    cfg = replace(
        TrainConfig(data_root="unused", normalization_path="unused"),
        accumulation_steps=accumulation,
        clip_grad_norm=100.0,
    )
    optimizer = torch.optim.SGD(expected.parameters(), lr=loop.learning_rate(cfg, 0, 3))
    losses = []
    for draw in range(3 * accumulation):
        batch = batch_for_draw(draw)
        loss, _ = loss_from_outputs(expected.linear(batch.node_features), batch.targets)
        (loss / (3 * accumulation)).backward()
        losses.append(float(loss.detach()))
    torch.nn.utils.clip_grad_norm_(
        expected.parameters(), 100.0, error_if_nonfinite=True
    )
    optimizer.step()
    for rank in range(3):
        actual = torch.load(tmp_path / f"rank{rank}.pt", weights_only=False)
        assert sorted(sample["draw"] for sample in actual["record"]["samples"]) == list(
            range(3 * accumulation)
        )
        assert actual["record"]["loss"] == pytest.approx(
            sum(losses) / len(losses), rel=2e-6
        )
        for key, value in expected.state_dict().items():
            torch.testing.assert_close(
                value, actual["state"][key], rtol=1e-6, atol=1e-7
            )
