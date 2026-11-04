"""Portable inference for the released base and sequential-transfer checkpoints.

The serialized geometry/parent paths are provenance, not runtime dependencies.
Physical scales are restored from the checkpoint; inference cannot change its inlet.
Training/resume validation remains in checkpoint.py and evaluate.py.
"""
from __future__ import annotations

import math
from pathlib import Path
import re

import numpy as np
import torch

from .checkpoint import SCHEMA_VERSION, load_pinn_checkpoint
from .model import JacobiNet, NetPINN
from .physics import PhysicsScales, THROAT_MODE, positive_peak_velocity
from .rff import RFFSpec
from .runtime import PRECISION_POLICY_NAME, canonical_sha256, file_sha256


def _validate_scales(scales: PhysicsScales) -> None:
    if scales.mode != THROAT_MODE or not re.fullmatch(r"\d{5}", scales.case_id):
        raise ValueError("Released weights require a five-digit case and throat scaling")
    if not re.fullmatch(r"[0-9a-f]{64}", scales.geometry_sha256):
        raise ValueError("Invalid geometry SHA-256")
    rho, mu = scales.rho_kg_m3, scales.dynamic_viscosity_pa_s
    rin, rmin = scales.inlet_radius_m, scales.minimum_radius_m
    if not all(math.isfinite(v) and v > 0 for v in (rho, mu, rin, rmin)) or rmin > rin:
        raise ValueError("Invalid physical constants or vessel radii")
    area_ratio = (rin / rmin) ** 2
    u0 = scales.inlet_mean_velocity_m_s * area_ratio
    expected = {
        "kinematic_viscosity_m2_s": mu / rho,
        "inlet_to_minimum_area_ratio": area_ratio,
        "length_scale_m": rin / 2,
        "velocity_scale_m_s": u0,
        "pressure_scale_pa": rho * u0**2,
        "reynolds_number": u0 * (rin / 2) / (mu / rho),
    }
    for key, value in expected.items():
        if not math.isclose(getattr(scales, key), value, rel_tol=1e-12, abs_tol=0):
            raise ValueError(f"Inconsistent checkpoint physical scale: {key}")


def load_flow_checkpoint(checkpoint, *, device="cpu", expected_sha256=None,
                         geometry=None, expected_peak=None):
    """Return (model, scales, payload), with strict state/configuration checks.

    ``geometry`` optionally verifies the exact centerline_sections.npz file.
    Query coordinates must use that geometry's aligned Cartesian frame in metres.
    The PINN already includes its frozen JacobiNet and RFF tensors.
    """
    checkpoint = Path(checkpoint)
    if expected_sha256 is not None and file_sha256(checkpoint) != expected_sha256:
        raise ValueError("Checkpoint SHA-256 mismatch")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("dtype") != "float32":
        raise ValueError("Expected a structured float32 flow checkpoint")
    scales = PhysicsScales.from_dict(payload["physics_scales"])
    _validate_scales(scales)
    if expected_peak is not None and not math.isclose(
        scales.inlet_peak_velocity_m_s, positive_peak_velocity(expected_peak), rel_tol=1e-12
    ):
        raise ValueError("Checkpoint inlet peak mismatch; inference cannot change its condition")
    if geometry is not None and file_sha256(geometry) != scales.geometry_sha256:
        raise ValueError("Geometry SHA-256 mismatch")
    if payload.get("inlet_condition") != scales.inlet_condition():
        raise ValueError("Checkpoint inlet summary differs from its physical scales")

    kind = payload.get("kind")
    if kind == "optimized_pinn":
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported base checkpoint schema")
        if payload.get("precision_policy") != PRECISION_POLICY_NAME:
            raise ValueError("Base checkpoint precision policy mismatch")
        state = payload["training_state"]
        if state.get("label_diagnostics_disabled") is not True:
            raise ValueError("Base checkpoint must declare physics-only selection")
        if state.get("configuration_sha256") != payload.get("configuration_sha256"):
            raise ValueError("Base checkpoint configuration identity mismatch")
    elif kind == "transfer_selected":
        if payload.get("schema") != "synthetic_peak_transfer_v1":
            raise ValueError("Unsupported transfer checkpoint schema")
        config = payload["configuration"]
        if canonical_sha256(config) != payload.get("configuration_sha256"):
            raise ValueError("Transfer configuration SHA-256 mismatch")
        if payload.get("case_id") != scales.case_id or config.get("case_id") != scales.case_id:
            raise ValueError("Transfer case identity mismatch")
        for key, value in (("target_peak_m_s", scales.inlet_peak_velocity_m_s),
                           ("target_mean_m_s", scales.inlet_mean_velocity_m_s)):
            if not math.isclose(config[key], value, rel_tol=1e-12):
                raise ValueError(f"Transfer configuration mismatch: {key}")
        if payload.get("parent_sha256") != config.get("parent_sha256"):
            raise ValueError("Transfer parent identity mismatch")
        if payload.get("label_diagnostics_disabled") is not True:
            raise ValueError("Transfer checkpoint must declare physics-only selection")
        completed, selected = payload["completed_steps"], payload["selected_step"]
        if type(completed) is not int or type(selected) is not int:
            raise ValueError("Transfer steps must be integers")
        if completed != config["steps"] or not 0 <= selected <= completed:
            raise ValueError("Invalid transfer selection step")
        score = payload["best_physics_validation_score"]
        if not math.isfinite(score) or score < 0:
            raise ValueError("Invalid transfer selection score")
    else:
        raise ValueError(f"Unsupported flow checkpoint kind: {kind!r}")

    config, tensors = payload["model_config"], payload["model_state_dict"]
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor) or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid/nonfinite checkpoint tensor: {name}")
        if tensor.is_floating_point() and tensor.dtype != torch.float32:
            raise ValueError(f"Checkpoint tensor must be float32: {name}")
    model = NetPINN(
        JacobiNet(), scales, rff_spec=RFFSpec.from_dict(config["rff_spec"]),
        base_B_xyz=tensors["rff_xyz.B"], base_B_rs=tensors["rff_rs.B"],
    ).to(device=device, dtype=torch.float32)
    if model.model_config != config:
        raise ValueError("Checkpoint model configuration does not match the released architecture")
    if kind == "optimized_pinn":
        load_pinn_checkpoint(checkpoint, model, scales, map_location=device)
    else:
        model.load_state_dict(tensors, strict=True)
    for parameter in model.jacobinet.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return model, scales, payload


def predict_points(model, scales, xyz_m, *, batch_size=32768):
    """Evaluate aligned Cartesian points in metres; return m/s and Pa arrays."""
    points = np.asarray(xyz_m, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("xyz_m must be a nonempty (N, 3) array")
    if not np.isfinite(points).all() or batch_size <= 0:
        raise ValueError("Points must be finite and batch_size positive")
    device = next(model.parameters()).device
    predictions = []
    with torch.no_grad():
        for start in range(0, len(points), batch_size):
            inputs = torch.as_tensor(points[start:start + batch_size] / scales.length_scale_m,
                                     dtype=torch.float32, device=device)
            predictions.append(model(inputs).cpu().numpy().astype(np.float64))
    values = np.concatenate(predictions)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite model predictions")
    return values[:, :3] * scales.velocity_scale_m_s, values[:, 3] * scales.pressure_scale_pa
