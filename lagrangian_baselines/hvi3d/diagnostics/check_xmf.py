"""Native XDMF2 CPU readback, deliberately isolated from h5py and Torch.

Compare every point/field byte against the JSON oracle emitted by check-h5
in a separate process.
No rendering pipeline, display, EGL context, or GPU is used.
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


def array_identity(array):
    import numpy as np

    value = np.ascontiguousarray(array)
    return {
        "shape": list(value.shape),
        "dtype": value.dtype.str,
        "sha256": hashlib.sha256(memoryview(value).cast("B")).hexdigest(),
    }


def leaves(output):
    if output.IsA("vtkDataSet"):
        return [output]
    result = []
    iterator = output.NewIterator()
    iterator.InitTraversal()
    while not iterator.IsDoneWithTraversal():
        item = iterator.GetCurrentDataObject()
        if item is not None and item.IsA("vtkDataSet"):
            result.append(item)
        iterator.GoToNextItem()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xmf", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA must be disabled"
    assert "h5py" not in sys.modules and "torch" not in sys.modules
    import numpy as np
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkVersion
    from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline
    from vtkmodules.vtkIOXdmf2 import vtkXdmfReader

    oracle = json.loads(args.oracle.read_text())
    assert oracle["status"] == "passed"
    began = time.perf_counter()
    errors, warnings = [], []
    report = {
        "status": "running",
        "reader": "vtkmodules.vtkIOXdmf2.vtkXdmfReader",
        "python": sys.executable,
        "vtk_version": vtkVersion.GetVTKVersion(),
        "xmf": str(args.xmf.resolve()),
        "xmf_sha256": hashlib.sha256(args.xmf.read_bytes()).hexdigest(),
        "oracle": str(args.oracle.resolve()),
        "oracle_sha256": hashlib.sha256(args.oracle.read_bytes()).hexdigest(),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "frames": [],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    try:
        reader = vtkXdmfReader()
        reader.AddObserver(
            "ErrorEvent", lambda *args: errors.append("reader ErrorEvent")
        )
        reader.AddObserver(
            "WarningEvent", lambda *args: warnings.append("reader WarningEvent")
        )
        reader.SetFileName(str(args.xmf.resolve()))
        reader.UpdateInformation()
        times = reader.GetOutputInformation(0).Get(
            vtkStreamingDemandDrivenPipeline.TIME_STEPS()
        )
        np.testing.assert_array_equal(times, oracle["times_seconds"])
        report["times_seconds"] = list(times)
        count = oracle["expected_particles"]
        for physical_time, expected in zip(times, oracle["frames"]):
            reader.UpdateTimeStep(physical_time)
            output = reader.GetOutputDataObject(0)
            blocks = leaves(output)
            assert len(blocks) == 1, f"Expected one particle block, got {len(blocks)}"
            block = blocks[0]
            assert block.GetNumberOfPoints() == count
            assert block.GetNumberOfCells() == count
            frame_report = {
                "frame": expected["frame"],
                "time_seconds": physical_time,
                "vtk_output_type": output.GetClassName(),
                "vtk_leaf_type": block.GetClassName(),
                "points": block.GetNumberOfPoints(),
                "cells": block.GetNumberOfCells(),
                "fields": {},
            }
            geometry = vtk_to_numpy(block.GetPoints().GetData()).reshape(count, 3)
            assert array_identity(geometry) == expected["fields"]["position"], (
                "Geometry differs from H5"
            )
            frame_report["geometry_equals_h5"] = True
            point_data = block.GetPointData()
            for name, target in expected["fields"].items():
                array = point_data.GetArray(name)
                assert array is not None, f"Missing VTK field {name}"
                assert array.GetNumberOfTuples() == count
                components = 9 if name == "stressd" else target["shape"][1]
                assert array.GetNumberOfComponents() == components
                values = vtk_to_numpy(array).reshape(count, components)
                expected_identity = (
                    expected["vtk_stressd_9"] if name == "stressd" else target
                )
                observed = array_identity(values)
                assert observed == expected_identity, (
                    f"VTK field {name} differs from H5 oracle"
                )
                frame_report["fields"][name] = {
                    **observed,
                    "byte_equal_h5_oracle": True,
                }
                if name == "stressd":
                    assert point_data.GetTensors().GetName() == "stressd"
                    frame_report["stressd_sample_9"] = values[:3].tolist()
                    frame_report["tensor6_expansion"] = [0, 1, 2, 1, 3, 4, 2, 4, 5]
            frame_report["static_fields"] = {}
            for name, target in oracle["static_fields"].items():
                array = point_data.GetArray(name)
                assert array is not None and array.GetNumberOfTuples() == count
                assert array.GetNumberOfComponents() == 1
                observed = array_identity(vtk_to_numpy(array).reshape(count, 1))
                assert observed == {
                    key: target[key] for key in ("shape", "dtype", "sha256")
                }, name
                frame_report["static_fields"][name] = {
                    **observed,
                    "byte_equal_h5_reference": True,
                }
            report["frames"].append(frame_report)
        assert not errors, errors
        assert "h5py" not in sys.modules and "torch" not in sys.modules
        report.update(
            status="passed",
            rendered=False,
            gpu_used=False,
            h5py_imported=False,
            torch_imported=False,
            errors=errors,
            warnings=warnings,
        )
    except BaseException as error:
        report.update(
            status="failed",
            error_type=type(error).__name__,
            error=str(error),
            errors=errors,
            warnings=warnings,
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - began
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(
            json.dumps(
                {
                    key: report.get(key)
                    for key in (
                        "status",
                        "vtk_version",
                        "times_seconds",
                        "elapsed_seconds",
                        "errors",
                        "warnings",
                    )
                }
            )
        )


if __name__ == "__main__":
    main()
