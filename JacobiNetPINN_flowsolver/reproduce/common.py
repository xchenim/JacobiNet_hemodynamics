"""Shared release-manifest and output helpers."""
from pathlib import Path
import json

from JacobiNetPINN_flowsolver.runtime import file_sha256

PACKAGE = Path(__file__).resolve().parents[1]
WORKSPACE = PACKAGE.parent


def read_manifest():
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
    records = manifest["records"]
    pairs = {(r["case_id"], r["peak_m_s"]) for r in records}
    expected = {(cid, peak) for cid in manifest["jacobinet_weights"] for peak in manifest["peaks_m_s"]}
    if manifest["schema_version"] != 1 or len(records) != 400 or pairs != expected or len(pairs) != 400:
        raise ValueError("Expected the complete 100-case, four-condition release manifest")
    return manifest


def verify_file(path, record):
    if not path.is_file():
        raise FileNotFoundError(f"Missing release input: {path}. See data/README.md for the pending dataset release.")
    if path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]:
        raise ValueError(f"Release input size/SHA-256 mismatch: {path}")


def select_records(manifest, case_ids=None, peaks=None):
    if case_ids and not set(case_ids).issubset(manifest["jacobinet_weights"]):
        raise ValueError("Unknown case ID; preserve its five digits")
    if peaks and not set(peaks).issubset(manifest["peaks_m_s"]):
        raise ValueError("Requested inlet peak is not included in the released weights")
    return [r for r in manifest["records"] if (not case_ids or r["case_id"] in case_ids)
            and (not peaks or r["peak_m_s"] in peaks)]


def prepare_output(path, protected):
    output = Path(path).resolve()
    sources = [PACKAGE, WORKSPACE / "AttentionCNN_3Dreconstruction",
               WORKSPACE / "RCA_generator", WORKSPACE / "data", *protected]
    for source in sources:
        source = Path(source).resolve()
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Output must be separate from code and input directories")
    output.mkdir(parents=True, exist_ok=False)
    return output


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
