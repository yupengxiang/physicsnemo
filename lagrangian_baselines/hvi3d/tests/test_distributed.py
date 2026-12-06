"""Three real Gloo ranks against an independent equal-sample SGD reference."""

import os
import socket
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp
from physicsnemo.distributed import DistributedManager

from ..config import TrainConfig
from ..graph.radius import make_graph
from ..runtime import distributed
from ..runtime.files import directory_lock
from ..task import loss_from_outputs
from ..training import step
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
        step.training_window = lambda root, seed, draw: ("case", 0)
        step.prepare_sample = lambda source, task, key, config, device, **kwargs: (
            batch_for_draw(key[2])
        )
        record = step.train_update(model, optimizer, None, None, cfg, 0, "cpu")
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
    optimizer = torch.optim.SGD(expected.parameters(), lr=step.learning_rate(cfg, 0, 3))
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


def _lock_worker(rank, port, directory):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE="3",
        RANK=str(rank),
        LOCAL_RANK=str(rank),
    )
    torch.set_num_threads(1)
    owned = distributed.initialize("cpu")
    directory = Path(directory)
    try:
        # The parent owns this directory for the lifetime of all three workers.
        # Every rank must see rank 0's failure instead of hanging in acquisition.
        with pytest.raises(RuntimeError, match="already in use"):
            with distributed.run_lock(directory / "blocked"):
                raise AssertionError("Acquisition should have failed on every rank")

        local_failure = False
        with pytest.MonkeyPatch.context() as patch:
            try:
                with distributed.run_lock(directory / "run"):
                    if rank == 0:
                        with pytest.raises(RuntimeError, match="already in use"):
                            with directory_lock(directory / "run"):
                                raise AssertionError("Rank 0 must own the directory")

                    def forbidden_collective(*args, **kwargs):
                        raise AssertionError("Lock cleanup must not wait for peers")

                    # Acquisition has completed; neither normal exit nor a
                    # rank-local exception may introduce another collective.
                    patch.setattr(distributed, "primary_call", forbidden_collective)
                    for name in (
                        "barrier",
                        "broadcast_object_list",
                        "all_gather_object",
                    ):
                        patch.setattr(torch.distributed, name, forbidden_collective)
                    if rank == 1:
                        raise RuntimeError("injected rank-local failure")
            except RuntimeError as error:
                assert rank == 1 and str(error) == "injected rank-local failure"
                local_failure = True
        # This is an explicit test rendezvous, outside the lock's cleanup path.
        torch.distributed.barrier()
        if rank == 0:
            with directory_lock(directory / "run"):
                assert not list((directory / "run").iterdir())
        torch.save(
            {"acquisition_failed": True, "local_failure": local_failure},
            directory / f"lock_rank{rank}.pt",
        )
    finally:
        distributed.close(owned)


def test_ddp_directory_lock_broadcast_and_rank_local_cleanup(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with directory_lock(tmp_path / "blocked"):
        workers = mp.spawn(
            _lock_worker, args=(port, str(tmp_path)), nprocs=3, join=False
        )
        deadline = time.monotonic() + 60
        try:
            while not workers.join(timeout=1):
                if time.monotonic() >= deadline:
                    pytest.fail("Three-rank lock regression exceeded 60 seconds")
        finally:
            for process in workers.processes:
                if process.is_alive():
                    process.terminate()
            for process in workers.processes:
                process.join(timeout=5)
    for rank in range(3):
        record = torch.load(tmp_path / f"lock_rank{rank}.pt", weights_only=False)
        assert record == {
            "acquisition_failed": True,
            "local_failure": rank == 1,
        }
