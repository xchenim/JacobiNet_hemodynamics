"""Predict velocity and pressure from a released flow checkpoint at SI coordinates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from JacobiNetPINN_flowsolver.checkpoint import prepare_training_output
from JacobiNetPINN_flowsolver.inference import load_flow_checkpoint, predict_points
from JacobiNetPINN_flowsolver.runtime import apply_matmul_precision_policy, file_sha256


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--points", type=Path, required=True,
                        help="NPY (N,3), or NPZ with xyz_m, in the aligned geometry frame, metres")
    parser.add_argument("--geometry", type=Path, required=True,
                        help="Matching centerline_sections.npz; verified against checkpoint SHA-256")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--expected-inlet-peak-velocity-m-s", type=float)
    args = parser.parse_args(argv)
    apply_matmul_precision_policy("ieee")
    model, scales, _ = load_flow_checkpoint(
        args.checkpoint, device=args.device, geometry=args.geometry,
        expected_peak=args.expected_inlet_peak_velocity_m_s,
    )
    if args.points.suffix.lower() == ".npz":
        with np.load(args.points, allow_pickle=False) as archive:
            points = archive["xyz_m"]
    else:
        points = np.load(args.points, allow_pickle=False)
    velocity, pressure = predict_points(model, scales, points)
    output = prepare_training_output(args.output_root, args.geometry.parent,
                                     input_paths=(args.checkpoint, args.points))
    np.savez_compressed(output / "predictions.npz", xyz_m=points,
                        velocity_m_s=velocity, pressure_pa=pressure)
    report = {"case_id": scales.case_id, "points": len(points), "device": args.device,
              "checkpoint_sha256": file_sha256(args.checkpoint),
              "geometry_sha256": scales.geometry_sha256,
              "inlet_condition": scales.inlet_condition()}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
