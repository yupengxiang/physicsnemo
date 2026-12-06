"""Explicit entry points for optional checks, benchmarks, and report tools."""

import argparse
import importlib
import sys

COMMANDS = {
    "benchmark": "benchmark_training",
    "plot-training": "plot_training",
    "check-env": "check_env",
    "check-h5": "check_h5",
    "check-xmf": "check_xmf",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] not in COMMANDS:
        parser.parse_args(arguments)
    # Each tool owns its options and --help. Import only the selected tool;
    # training and CLI discovery must not load VTK, plotting libraries, or CUDA.
    module = importlib.import_module(f"{__package__}.{COMMANDS[arguments[0]]}")
    return module.main(arguments[1:]) or 0


if __name__ == "__main__":
    raise SystemExit(main())
