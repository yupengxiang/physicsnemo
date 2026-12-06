"""Plot a current run's measured update and frozen-validation logs."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output stem; PNG and PDF are produced",
    )
    args = parser.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..schema import FIELD_NAMES

    config = json.loads((args.run / "configuration.json").read_text())
    updates = [
        json.loads(line)
        for line in (args.run / "updates.jsonl").read_text().splitlines()
    ]
    path = args.run / "validation.jsonl"
    validation = (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    steps = [item["update"] for item in updates]
    axes[0, 0].plot(steps, [item["loss"] for item in updates], label="Train")
    if validation:
        axes[0, 0].plot(
            [item["update"] for item in validation],
            [item["loss"] for item in validation],
            marker="o",
            label="Fixed Valid cores",
        )
    axes[0, 0].set(title="Seven-field increment MSE", yscale="log")
    axes[0, 0].legend()
    for name in FIELD_NAMES:
        axes[0, 1].plot(
            steps, [item["field_losses"][name] for item in updates], label=name
        )
    axes[0, 1].set(title="Per-field MSE", yscale="log")
    axes[0, 1].legend(fontsize=8, ncol=2)
    axes[0, 2].plot(steps, [item["learning_rate"] for item in updates])
    axes[0, 2].set_title("Learning rate")
    axes[1, 0].plot(
        steps, [item["grad_norm"] for item in updates], label="Before clipping"
    )
    axes[1, 0].axhline(
        config["clip_grad_norm"], color="red", linestyle="--", label="Clip threshold"
    )
    axes[1, 0].set_title("Gradient norm")
    axes[1, 0].legend()
    axes[1, 1].plot(steps, [item["total_seconds"] for item in updates])
    axes[1, 1].set_title("Update compute time (s)")
    for key in ("peak_allocated_gib", "peak_reserved_gib"):
        if all(key in rank for item in updates for rank in item["ranks"]):
            axes[1, 2].plot(
                steps,
                [max(rank[key] for rank in item["ranks"]) for item in updates],
                label=key.replace("peak_", "").replace("_", " "),
            )
    axes[1, 2].set_title("Maximum rank GPU memory (GiB)")
    if axes[1, 2].lines:
        axes[1, 2].legend()
    for axis in axes.flat:
        axis.set_xlabel("Completed optimizer update")
        axis.grid(alpha=0.2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in (".png", ".pdf"):
        fig.savefig(args.output.with_suffix(extension), dpi=160)
    plt.close(fig)
    return 0
