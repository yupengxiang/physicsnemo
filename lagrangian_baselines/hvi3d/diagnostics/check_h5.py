"""Read a real prediction with NLS; emit small byte-exact oracles for native VTK.

Run with the existing neural_lagrangian_solver Python and CUDA_VISIBLE_DEVICES=''.
This process may import h5py; the companion check-xmf process deliberately does not.
No renderer or training model is constructed.
"""

# Assertions identify the first mismatch in the independent readback.
# ruff: noqa: S101

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

FIELDS = (
    ("pos", "position", 3),
    ("vel", "velocity", 3),
    ("density", "density", 1),
    ("energy", "energy", 1),
    ("stressd", "stressd", 6),
    ("eps_equiv", "eps_equiv", 1),
    ("damage", "damage", 1),
)


def array_identity(array):
    import numpy as np

    value = np.ascontiguousarray(array)
    return {
        "shape": list(value.shape),
        "dtype": value.dtype.str,
        "sha256": hashlib.sha256(memoryview(value).cast("B")).hexdigest(),
    }


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            result.update(chunk)
    return result.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_h5", type=Path)
    parser.add_argument("gt_index", type=Path)
    parser.add_argument("case_key")
    parser.add_argument("report", type=Path)
    parser.add_argument("--expected-particles", required=True, type=int)
    parser.add_argument("--expected-frames", nargs="+", type=int, default=[1, 2])
    parser.add_argument(
        "--nls-root",
        type=Path,
        default=Path("/home/jade/Projects/NeuralLagrangianSolver"),
    )
    args = parser.parse_args(argv)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA must be disabled"
    import h5py
    import numpy as np

    sys.path.insert(0, str(args.nls_root))
    from visualization.data import PairedTrajectory

    began = time.perf_counter()
    report = {
        "status": "running",
        "reader": "visualization.data.PairedTrajectory",
        "python": sys.executable,
        "h5py_version": h5py.__version__,
        "hdf5_version": h5py.version.hdf5_version,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "prediction_h5": str(args.prediction_h5.resolve()),
        "prediction_h5_sha256": file_digest(args.prediction_h5),
        "gt_index": str(args.gt_index.resolve()),
        "case_key": args.case_key,
        "expected_particles": args.expected_particles,
        "frames": [],
    }
    try:
        with PairedTrajectory(args.prediction_h5, args.gt_index, args.case_key) as pair:
            assert pair.start_frame == 0
            assert pair.frame_indices.tolist() == args.expected_frames
            assert pair.pred["position"].shape == (
                len(args.expected_frames),
                args.expected_particles,
                3,
            )
            assert pair.pred.attrs["complete"] and pair.pred.file.attrs["complete"]
            identity = json.loads(pair.pred.file.attrs["identity"])
            report.update(
                case_name=pair.case_name,
                frame_indices=pair.frame_indices.tolist(),
                source_identity=identity,
                export_identity_sha256=pair.pred.file.attrs["identity_sha256"],
                initial_time_seconds=float(pair.times[0]),
                static_fields={},
            )
            expected_times = pair.times[pair.frame_indices]
            np.testing.assert_array_equal(pair.pred["times"][:], expected_times)
            report["times_seconds"] = expected_times.tolist()
            report["aligned_frames"] = [
                {
                    "frame": frame,
                    "time_seconds": physical_time,
                    "prediction_row": index if group is pair.pred else None,
                }
                for frame, physical_time, _, (group, index) in pair.aligned_frames()
            ]
            assert [row["frame"] for row in report["aligned_frames"]] == [
                0,
                *args.expected_frames,
            ]
            for name in ("particle_id", "object", "mass_initial", "density_initial"):
                prediction = np.asarray(pair.pred[f"reference/{name}"][:]).reshape(
                    args.expected_particles, 1
                )
                truth = np.asarray(pair.gt[name][:]).reshape(args.expected_particles, 1)
                np.testing.assert_array_equal(prediction, truth)
                report["static_fields"][name] = {
                    **array_identity(prediction),
                    "equals_gt_original_row_order": True,
                }
            ids = pair.pred["reference/particle_id"][:].reshape(-1)
            assert (
                ids.dtype == np.dtype("int64")
                and len(np.unique(ids)) == args.expected_particles
            )
            report["particle_id_endpoints"] = [int(ids[0]), int(ids[-1])]
            for row, frame in enumerate(pair.frame_indices):
                frame_report = {
                    "frame": int(frame),
                    "time_seconds": float(expected_times[row]),
                    "fields": {},
                }
                for logical_name, h5_name, width in FIELDS:
                    prediction = pair.read(pair.pred, logical_name, row)
                    truth = pair.read(pair.gt, logical_name, int(frame))
                    assert (
                        prediction.shape
                        == truth.shape
                        == (args.expected_particles, width)
                    )
                    assert prediction.dtype == np.dtype("float32")
                    frame_report["fields"][h5_name] = array_identity(prediction)
                    if h5_name == "stressd":
                        # HVI Tensor6 is xx,xy,xz,yy,yz,zz. VTK exposes a row-major 3x3 tensor.
                        expanded = prediction[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]]
                        frame_report["vtk_stressd_9"] = array_identity(expanded)
                        frame_report["stressd_sample_6"] = prediction[:3].tolist()
                        frame_report["stressd_expected_sample_9"] = expanded[
                            :3
                        ].tolist()
                report["frames"].append(frame_report)
        report.update(
            status="passed",
            seven_fields_read=True,
            particle_ids_equal_gt_original_order=True,
            physical_times_equal_gt=True,
            rendered=False,
            gpu_used=False,
        )
    except BaseException as error:
        report.update(
            status="failed",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - began
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(
            json.dumps(
                {
                    key: report.get(key)
                    for key in (
                        "status",
                        "case_name",
                        "expected_particles",
                        "frame_indices",
                        "times_seconds",
                        "elapsed_seconds",
                    )
                }
            )
        )


if __name__ == "__main__":
    main()
