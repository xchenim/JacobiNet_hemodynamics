"""Verify all release hashes, checkpoint formats, frozen geometry and transfer ancestry."""
from pathlib import Path
import argparse
import json
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from JacobiNetPINN_flowsolver.inference import load_flow_checkpoint
from JacobiNetPINN_flowsolver.reproduce.common import (
    PACKAGE, WORKSPACE, prepare_output, read_manifest, select_records, verify_file, write_json,
)
from JacobiNetPINN_flowsolver.runtime import apply_matmul_precision_policy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-root", type=Path, default=PACKAGE / "weights")
    parser.add_argument("--geometry-root", type=Path,
                        help="Optional cases directory containing case_id/centerline_sections.npz")
    parser.add_argument("--output-root", type=Path, default=WORKSPACE / "outputs/weight_audit")
    parser.add_argument("--case-id", action="append")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    apply_matmul_precision_policy("ieee")
    manifest = read_manifest()
    records = select_records(manifest, args.case_id)
    protected = [args.weights_root] + ([args.geometry_root] if args.geometry_root else [])
    output = prepare_output(args.output_root, protected)
    base_tensors, jacobi_tensors, results = {}, {}, []
    by_pair = {(r["case_id"], r["peak_m_s"]): r for r in records}
    for r in records:
        cid, peak = r["case_id"], r["peak_m_s"]
        row = {"case_id": cid, "peak_m_s": peak}
        try:
            checkpoint = args.weights_root / r["weight"]["path"]
            verify_file(checkpoint, r["weight"])
            geometry = args.geometry_root / cid / "centerline_sections.npz" if args.geometry_root else None
            model, scales, payload = load_flow_checkpoint(
                checkpoint, expected_sha256=r["weight"]["sha256"], geometry=geometry, expected_peak=peak)
            if scales.case_id != cid or payload["kind"] != r["kind"]:
                raise ValueError("Manifest/checkpoint identity mismatch")
            if cid not in jacobi_tensors:
                path = args.weights_root / cid / "jacobinet.pth"
                verify_file(path, manifest["jacobinet_weights"][cid])
                jacobi = torch.load(path, weights_only=True, map_location="cpu")
                if jacobi["kind"] != "jacobinet" or jacobi["case_id"] != cid:
                    raise ValueError("JacobiNet case identity mismatch")
                if jacobi["geometry_sha256"] != scales.geometry_sha256:
                    raise ValueError("JacobiNet geometry identity mismatch")
                jacobi_tensors[cid] = jacobi["model_state_dict"]
            if any(not torch.equal(v, model.jacobinet.state_dict()[k]) for k, v in jacobi_tensors[cid].items()):
                raise ValueError("Embedded and standalone JacobiNet states differ")
            tensors = payload["model_state_dict"]
            if peak == .144:
                base_tensors[cid] = {k: v for k, v in tensors.items() if k.startswith(("jacobinet.", "rff_"))}
            else:
                previous = manifest["peaks_m_s"][manifest["peaks_m_s"].index(peak) - 1]
                if payload["parent_sha256"] != by_pair[cid, previous]["weight"]["sha256"]:
                    raise ValueError("Transfer parent differs from the preceding released checkpoint")
                if payload["base_0144_sha256"] != by_pair[cid, .144]["weight"]["sha256"]:
                    raise ValueError("Transfer base identity mismatch")
                if payload["configuration"]["source_peak_m_s"] != previous:
                    raise ValueError("Transfer source inlet mismatch")
                if any(not torch.equal(v, tensors[k]) for k, v in base_tensors[cid].items()):
                    raise ValueError("Frozen geometry or RFF tensors changed during transfer")
            with torch.no_grad():
                values = model(torch.zeros((8, 3), dtype=torch.float32))
            if not torch.isfinite(values).all():
                raise ValueError("Forward smoke check returned nonfinite values")
            row.update(status="passed", kind=payload["kind"], geometry_verified=geometry is not None)
        except Exception as error:
            row.update(status="failed", error=str(error))
        results.append(row)
    summary = {"flow_checkpoints": len(results), "jacobinet_checkpoints": len(jacobi_tensors),
               "passed": sum(r["status"] == "passed" for r in results),
               "failed": sum(r["status"] == "failed" for r in results),
               "cfd_metrics_recomputed": False, "device": "cpu", "torch": torch.__version__}
    write_json(output / "results.json", results)
    write_json(output / "summary.json", summary)
    print(json.dumps(summary))
    return int(summary["failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
