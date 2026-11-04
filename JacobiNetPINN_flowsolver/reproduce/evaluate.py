"""Replay four-condition flow, pressure-drop and WSS results against matched CFD.

Inputs are checksum-verified archived CFD samples, not fresh Fluent solves.
The 400 pairs share 100 geometries; pooled statistics are descriptive.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import trimesh

from JacobiNetPINN_flowsolver import metrics
from JacobiNetPINN_flowsolver.inference import load_flow_checkpoint, predict_points
from JacobiNetPINN_flowsolver.reproduce.common import (
    PACKAGE, WORKSPACE, prepare_output, read_manifest, select_records, verify_file, write_json,
)
from JacobiNetPINN_flowsolver.runtime import apply_matmul_precision_policy
from JacobiNetPINN_flowsolver.wss import area_weighted_metrics, compute_wss

RTOL, ATOL = 1e-5, 1e-7
GROUPS = {"all": (0, 100), "0_25": (0, 25), "25_50": (25, 50),
          "50_70": (50, 70), "70_100": (70, 100)}


def compare(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Comparison requires aligned finite arrays")
    return {"bitwise_equal": bool(np.array_equal(actual, expected)),
            "max_abs_difference": float(np.max(np.abs(actual - expected))),
            "accepted": bool(np.allclose(actual, expected, rtol=RTOL, atol=ATOL))}


def surface_pressure(model, scales, case, boundary):
    """STL triangle-area-weighted pressure, identical to the source protocol."""
    with np.load(case / "centerline_sections.npz", allow_pickle=False) as geometry:
        centers, radii = geometry["centers_m"], geometry["radii_m"]
    index = 0 if boundary == "inlet" else -1
    surface = trimesh.load_mesh(case / "geometry" / f"{boundary}.stl", process=False)
    points = np.asarray(surface.triangles_center, dtype=np.float64)
    areas = np.asarray(surface.area_faces, dtype=np.float64)
    if not len(points) or not np.all(areas > 0):
        raise ValueError("Invalid inlet/outlet surface")
    radial = np.linalg.norm(points - centers[index], axis=1)
    q = (radii[index] ** 2 - radial**2) / radii[index] ** 2
    inputs = torch.as_tensor(np.column_stack((points / scales.length_scale_m, q,
        np.full(len(points), 0.0 if index == 0 else 1.0))), dtype=torch.float64)
    return metrics._surface_model_pressure(model, inputs, areas, scales)


def evaluate_record(record, args, reference_dirs):
    started = time.perf_counter()
    cid, peak = record["case_id"], record["peak_m_s"]
    case = args.geometry_root / cid
    reference = reference_dirs[peak] / "cases" / cid
    checkpoint = args.weights_root / record["weight"]["path"]
    verify_file(checkpoint, record["weight"])
    for name, identity in record["geometry_files"].items():
        verify_file(case / name, identity)
    for name, identity in record["reference_files"].items():
        verify_file(reference / name, identity)
    model, scales, payload = load_flow_checkpoint(checkpoint, device=args.device,
        expected_sha256=record["weight"]["sha256"], geometry=case / "centerline_sections.npz",
        expected_peak=peak)
    if scales.case_id != cid or payload["kind"] != record["kind"]:
        raise ValueError("Manifest/checkpoint identity mismatch")
    with np.load(reference / "evaluation_arrays.npz", allow_pickle=False) as archive:
        points = archive["points_physical"]
        truth_v, truth_p = archive["cfd_velocity_m_s"], archive["cfd_pressure_pa"]
        velocity, pressure = predict_points(model, scales, points[:, :3])
        comparisons = {"velocity_m_s": compare(velocity, archive["pinn_velocity_m_s"]),
                       "pressure_pa": compare(pressure, archive["pinn_pressure_pa"])}
        masks, eligible, reverse_count = metrics.published_region_masks(
            points[:, 4], archive["cfd_axial_velocity_m_s"])
        calculated = {}
        for region, mask in masks.items():
            if not mask.any():
                raise ValueError(f"Empty evaluation region: {region}")
            calculated[f"{region}_velocity_relative_l2"] = (
                None if region == "post_stenotic" and not eligible else
                metrics._vector_relative_l2(velocity[mask], truth_v[mask]))
            calculated[f"{region}_pressure_relative_l2"] = (
                None if region == "post_stenotic" and not eligible else
                metrics.relative_l2(pressure[mask], truth_p[mask]))
        with np.load(reference / "cfd_wall_faces.npz", allow_pickle=False) as wall:
            wss, speed = compute_wss(model, wall["centroid_m"], wall["unit_normal"],
                length_scale_m=scales.length_scale_m, velocity_scale_m_s=scales.velocity_scale_m_s,
                viscosity_pa_s=scales.dynamic_viscosity_pa_s, device=torch.device(args.device), batch_size=4096)
            wm = area_weighted_metrics(wss, wall["cfd_wss_pa"], wall["area_m2"])
        comparisons["wss_pa"] = compare(wss, archive["pinn_wss_pa"])
        comparisons["wall_speed_m_s"] = compare(speed, archive["pinn_wall_speed_m_s"])
    drop = surface_pressure(model, scales, case, "inlet") - surface_pressure(model, scales, case, "outlet")
    truth_drop = record["cfd_pressure_drop_pa"]
    if not np.isfinite(truth_drop) or truth_drop <= 0:
        raise ValueError("Invalid CFD pressure drop")
    error = abs(drop - truth_drop)
    calculated.update(pressure_drop_absolute_error_pa=error,
                      pressure_drop_absolute_percentage_error=100 * error / abs(truth_drop),
                      wss_relative_l2=wm["relative_l2"],
                      low_wss_area_error_percentage_points=100 * wm["low_area_fraction_difference"],
                      high_wss_area_error_percentage_points=100 * wm["high_area_fraction_difference"])
    comparisons["pressure_drop_pa"] = compare(drop, record["reference_pinn_pressure_drop_pa"])
    metric_comparisons = {}
    for key, expected in record["reference_metrics"].items():
        value = calculated[key]
        if expected is None or value is None:
            metric_comparisons[key] = {"accepted": value is None and expected is None}
        else:
            metric_comparisons[key] = compare(value, expected)
    passed = all(c["accepted"] for c in [*comparisons.values(), *metric_comparisons.values()])
    return {"case_id": cid, "peak_m_s": peak, "status": "computed", "replay_matched": passed,
            "checkpoint_sha256": record["weight"]["sha256"], "inlet_condition": scales.inlet_condition(),
            "original_stenosis_percent": record["original_stenosis_percent"],
            "evaluation_points": len(points), "post_stenotic_eligible": eligible,
            "reverse_flow_points": reverse_count, "metrics": calculated,
            "pinn_pressure_drop_pa": drop, "cfd_pressure_drop_pa": truth_drop,
            "array_comparisons": comparisons, "metric_comparisons": metric_comparisons,
            "seconds": time.perf_counter() - started}


def aggregate(results):
    computed = [r for r in results if r["status"] == "computed"]
    groups, counts = {}, {}
    for name, (low, high) in GROUPS.items():
        rows = [r for r in computed if low <= r["original_stenosis_percent"] < high]
        counts[name], groups[name] = len(rows), {}
        keys = computed[0]["metrics"] if computed else []
        for key in keys:
            values = [r["metrics"][key] for r in rows if r["metrics"][key] is not None]
            groups[name][key] = {"n": len(values), "mean": float(np.mean(values)) if values else None,
                                "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
    return {"groups": groups, "group_counts": counts,
            "unit": "geometry-condition pair", "statistics": "arithmetic mean and sample SD (ddof=1)"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-root", type=Path, default=WORKSPACE / "synthetic_100/cases")
    parser.add_argument("--reference-root", type=Path, default=WORKSPACE / "evaluation")
    parser.add_argument("--reference-dir", action="append", default=[], metavar="PEAK=PATH",
                        help="Override a condition folder containing cases/<case_id>; repeat per condition")
    parser.add_argument("--weights-root", type=Path, default=PACKAGE / "weights")
    parser.add_argument("--output-root", type=Path, default=WORKSPACE / "outputs/flow_400")
    parser.add_argument("--case-id", action="append")
    parser.add_argument("--peak", type=float, action="append")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    apply_matmul_precision_policy("ieee")
    manifest = read_manifest()
    records = select_records(manifest, args.case_id, args.peak)
    references = {p: args.reference_root / f"peak_{p:.3f}" for p in manifest["peaks_m_s"]}
    for override in args.reference_dir:
        peak, path = override.split("=", 1)
        if float(peak) not in references:
            raise ValueError("Unknown reference inlet peak")
        references[float(peak)] = Path(path)
    if not args.geometry_root.is_dir() or any(not references[r["peak_m_s"]].is_dir() for r in records):
        parser.error("Matching geometry/CFD references are missing. See data/README.md; the new dataset upload is pending.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu for a CPU replay")
    output = prepare_output(args.output_root, [args.geometry_root, args.weights_root, *references.values()])
    results = []
    for record in records:
        try:
            result = evaluate_record(record, args, references)
        except Exception as error:
            result = {"case_id": record["case_id"], "peak_m_s": record["peak_m_s"],
                      "status": "failed", "error": str(error)}
        results.append(result)
        write_json(output / f"peak_{record['peak_m_s']:.3f}" / record["case_id"] / "result.json", result)
        print(json.dumps({"completed": len(results), "total": len(records),
                          **{k: result[k] for k in ("case_id", "peak_m_s", "status")},
                          "matched": result.get("replay_matched"), "error": result.get("error")}), flush=True)
    table = aggregate(results)
    full = len(results) == 400 and all(r["status"] == "computed" for r in results)
    table_comparisons = []
    if full:
        for group, group_metrics in manifest["expected_table2"]["groups"].items():
            for key, expected in group_metrics.items():
                actual = table["groups"][group][key]
                accepted = actual["n"] == expected["n"]
                for stat in ("mean", "sample_sd"):
                    a, e = actual[stat], expected[stat]
                    accepted &= (a is None and e is None) if (a is None or e is None) else compare(a, e)["accepted"]
                table_comparisons.append({"group": group, "metric": key, "accepted": bool(accepted)})
    summary = {"selected_pairs": len(records), "computed": sum(r["status"] == "computed" for r in results),
               "failed": sum(r["status"] == "failed" for r in results),
               "matched": sum(r.get("replay_matched", False) for r in results), "full_cohort": full,
               "table2_cells_compared": len(table_comparisons),
               "table2_cells_failed": sum(not r["accepted"] for r in table_comparisons),
               "device": args.device, "torch": torch.__version__, "rtol": RTOL, "atol": ATOL,
               "cfd_rerun": False, "training_rerun": False}
    write_json(output / "all_results.json", results)
    write_json(output / "table2_summary.json", table)
    write_json(output / "table2_comparison.json", table_comparisons)
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return int(summary["matched"] != len(records) or summary["table2_cells_failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
