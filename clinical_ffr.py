"""Clinical FFR post-processing (Methods, "Angiography-derived fractional flow reserve", Eqs. (36)-(40)); standard library only.
lesion_dp_pa: area-weighted inlet minus outlet static pressure, in pascals,
after dimensionalization; exclude the two unmodeled healthy-segment losses.
Use the same flow condition for the lesion and both healthy segments.
Q [mL/min] is volume flow (area x mean velocity), not area x peak velocity.
Healthy lengths/diameters are in mm; viscosity is in Pa.s (default 0.004).
The study assumes 15 mm from the reconstruction outlet to the distal sensor.
SBP, DBP and measured hyperemic Pa are in mmHg; measured Pa takes precedence
and is NOT reduced by 6 mmHg. Returns unrounded FFR and total loss [Pa].
"""
from math import isfinite, pi


def healthy_loss_pa(q_ml_min, length_mm, diameter_mm, mu=0.004):
    """Hagen-Poiseuille loss in one unmodeled, constant-diameter segment."""
    if not all(map(isfinite, (q_ml_min, length_mm, diameter_mm, mu))):
        raise ValueError("Healthy-segment inputs must be finite.")
    if min(q_ml_min, length_mm) < 0 or min(diameter_mm, mu) <= 0:
        raise ValueError("Require Q, length >= 0 and diameter, viscosity > 0.")
    q, length, diameter = q_ml_min / 6e7, length_mm / 1000, diameter_mm / 1000
    return 128 * mu * length * q / (pi * diameter**4)


def compute_ffr(lesion_dp_pa, proximal_dp_pa, distal_dp_pa, *,
                sbp=None, dbp=None, pa_mmhg=None):
    """Add each pressure-loss component once; do not clip the resulting FFR."""
    if pa_mmhg is None:
        if sbp is None or dbp is None:
            raise ValueError("Supply measured hyperemic Pa, or both SBP and DBP.")
        pa_mmhg = (sbp + 2 * dbp) / 3 - 6
    total_dp_pa = lesion_dp_pa + proximal_dp_pa + distal_dp_pa
    if not all(map(isfinite, (total_dp_pa, pa_mmhg))) or pa_mmhg <= 0:
        raise ValueError("Require finite losses and a positive aortic pressure.")
    return {"FFR": 1 - total_dp_pa / (133.322 * pa_mmhg),
            "total_dp_pa": total_dp_pa, "aortic_pressure_mmhg": pa_mmhg}


if __name__ == "__main__":
    # Illustrative inputs only, NOT patient data; replace with matched inputs.
    proximal = healthy_loss_pa(q_ml_min=100, length_mm=30, diameter_mm=3)
    distal = healthy_loss_pa(q_ml_min=100, length_mm=15, diameter_mm=2.5)
    print("MAP-6:", compute_ffr(1000, proximal, distal, sbp=120, dbp=80))
    print("Measured Pa:", compute_ffr(1000, proximal, distal, pa_mmhg=90))
