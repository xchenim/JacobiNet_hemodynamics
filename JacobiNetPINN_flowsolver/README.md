# JacobiNet PINN flow solver

Steady incompressible flow prediction using learned vessel coordinates and a
Fourier-feature PINN. The release contains 100 geometry-specific JacobiNets and
400 flow checkpoints for four flow conditions.

## Supplied checkpoints

Each geometry has the following flow checkpoints:

| File | Checkpoint kind |
|---|---|
| `pinn_0.144.pth` | `optimized_pinn` (base) |
| `pinn_0.169.pth` | `transfer_selected` |
| `pinn_0.209.pth` | `transfer_selected` |
| `pinn_0.383.pth` | `transfer_selected` |

The source condition is trained with the severity-dependent 10k/20k/30k/40k
horizon. Each subsequent condition uses 1,000 physics-only updates from the
preceding selected checkpoint; the selected step can precede the last update.
The [manifest](reproduce/manifest.json) identifies every supplied file.

The coordinate transform and trial functions are implemented in
[model.py](model.py) and [runtime.py](runtime.py), with physical scales in
[physics.py](physics.py). See manuscript Sections 2.2.2–2.2.4 for the formulation.

## Install

Tested with Python 3.12.4, PyTorch 2.4.1+cu124 and an NVIDIA RTX 4090 D.
Run from the parent repository directory:

```bash
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r JacobiNetPINN_flowsolver/requirements.txt
```

CPU inference is supported; install the CPU PyTorch wheel and pass `--device cpu`.
Training requires CUDA. Flow prediction uses float32 with TF32 disabled.
CPU/backend changes can cause small numerical differences.

## Verify weights without external data

```bash
python JacobiNetPINN_flowsolver/reproduce/audit_weights.py --output-root outputs/weight_audit
```

Checks all 500 file hashes, loads 400 flow models, verifies the frozen JacobiNet
and RFF states, checks the sequential parent hashes, and runs finite-output
smoke checks. Add `--geometry-root data_opensource/geometry` to verify the
geometry from the [published dataset](../data/README.md).

## Predict at physical points

Use [predict.py](predict.py) for **either checkpoint format**. Coordinates must
belong to the checkpoint's vessel, in its aligned frame with inflow along +z.
Input is an `(N,3)` NPY array in metres, or an NPZ containing `xyz_m`.

Download and extract the [data archive](../data/README.md) first. For a small
example, use the centerline coordinates of case `00035` as query points:

```bash
python -c "from pathlib import Path; import numpy as np; p = Path('outputs/query_00035'); p.mkdir(parents=True, exist_ok=True); g = np.load('data_opensource/geometry/00035/centerline_sections.npz', allow_pickle=False); np.save(p / 'points.npy', g['centers_m'])"
```

```bash
python JacobiNetPINN_flowsolver/predict.py \
  --checkpoint JacobiNetPINN_flowsolver/weights/00035/pinn_0.144.pth \
  --geometry data_opensource/geometry/00035/centerline_sections.npz \
  --points outputs/query_00035/points.npy --device cpu \
  --output-root outputs/prediction_00035_0144
```

Outputs are `predictions.npz` (`xyz_m`, `velocity_m_s`, `pressure_pa`) and
`report.json`. Geometry identity is verified by SHA-256. The checkpoint already
contains its frozen JacobiNet and RFF tensors; inputs are resolved from the CLI paths.
Selecting a different inlet requires its corresponding trained checkpoint.

## Train

For a prepared training case, run [train_jacobinet.py](train_jacobinet.py) for
the coordinate model, then [train_pinn.py](train_pinn.py) for the base flow model.
Both require CUDA and a new/empty output directory outside the inputs and code.
Prepare `centerline_sections.npz`, `case_metadata.json` and `train_1e-4.xlsx`
in the case directory using the formats in [physics.py](physics.py) and
[dataset.py](dataset.py).
Use each script's `--help` for the available arguments.

```bash
python JacobiNetPINN_flowsolver/train_pinn.py \
  --case-root path/to/training_case --case-id 04956 \
  --jacobinet-checkpoint JacobiNetPINN_flowsolver/weights/04956/jacobinet.pth \
  --inlet-peak-velocity-m-s 0.144 --scheduler-horizon-steps 10000 \
  --output-root outputs/train_04956_0144
```

Seed is 99. JacobiNet stops at hard-boundary RMSE below `1e-3`, capped at
100,000 steps. Base PINN training selects the lowest fixed-validation PDE score
within the chosen horizon without CFD labels. `--resume-checkpoint` resumes
training for the same physical condition.

## License

Project-owned code: [MIT](LICENSE), **Xi Chen, et al.** Dependencies retain their licenses.
