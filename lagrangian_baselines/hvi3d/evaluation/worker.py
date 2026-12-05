"""Execute assigned cases in one GPU process after device visibility is set."""

import argparse
import json
import traceback
from pathlib import Path


def run_worker(job):
    import torch

    from ..checkpoint import load_checkpoint
    from ..config import EvalConfig, validate
    from ..data.hdf5 import HVISource, InvalidCaseData
    from ..models.gns import ModelSpec, build_model
    from ..runtime.device import configure_device
    from ..runtime.files import write_json
    from ..task import HVI3DTask
    from .rollout import run_case

    config = validate(EvalConfig(**job["config"]))
    device = torch.device("cuda:0")
    output = Path(job["output"])
    device_record = configure_device(device, config.gpu_memory_limit_gib)
    write_json(
        output / f"_records/{job['split']}.device{job['rank']}.json", device_record
    )
    checkpoint = load_checkpoint(job["checkpoint"])
    model = build_model(ModelSpec(**checkpoint["model_spec"])).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    task = HVI3DTask(checkpoint["normalization"])
    progress = output / f"_records/{job['split']}.progress{job['rank']}.json"
    with HVISource(job["index"]) as source:
        for case in job["cases"]:
            failure = None
            try:
                run_case(
                    model,
                    task,
                    source,
                    case,
                    checkpoint["radius"],
                    config,
                    device,
                    output / job["split"],
                    job["identity"],
                    export=job["export"],
                    progress_path=progress,
                )
            except (
                torch.cuda.OutOfMemoryError,
                InvalidCaseData,
                FloatingPointError,
            ) as error:
                failure = {
                    "case_key": case,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "identity": job["identity"],
                    "traceback": traceback.format_exc(),
                }
            except Exception as error:
                write_json(
                    output / job["split"] / case / "failure.json",
                    {
                        "case_key": case,
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "identity": job["identity"],
                        "traceback": traceback.format_exc(),
                        "worker_fatal": True,
                    },
                )
                raise
            # Exiting the exception block releases the traceback and its GPU tensors.
            if failure is not None:
                write_json(output / job["split"] / case / "failure.json", failure)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Internal assigned-case worker")
    parser.add_argument("--job", required=True)
    run_worker(json.loads(Path(parser.parse_args().job).read_text()))
