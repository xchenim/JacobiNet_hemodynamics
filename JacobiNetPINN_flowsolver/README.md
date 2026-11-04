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
Training requires CUDA. Full replay defaults to CUDA, matching the reference
protocol. Model calculations use float32, metric reductions float64, and TF32
is disabled. CPU/backend changes can cause small numerical differences.

## Verify weights without external data

```bash
python JacobiNetPINN_flowsolver/reproduce/audit_weights.py --output-root outputs/weight_audit
```

Checks all 500 file hashes, loads 400 flow models, verifies the frozen JacobiNet
and RFF states, checks the sequential parent hashes, and runs finite-output
smoke checks. This command does not establish agreement with CFD.

## Predict at physical points

Use [predict.py](predict.py) for **either checkpoint format**. Coordinates must
belong to the checkpoint's vessel, in its aligned frame with inflow along +z.
Input is an `(N,3)` NPY array in metres, or an NPZ containing `xyz_m`.

```bash
python JacobiNetPINN_flowsolver/predict.py \
  --checkpoint JacobiNetPINN_flowsolver/weights/04956/pinn_0.383.pth \
  --geometry synthetic_100/cases/04956/centerline_sections.npz \
  --points query_points.npy --device cuda \
  --expected-inlet-peak-velocity-m-s 0.383 \
  --output-root outputs/prediction_04956_0383
```

Outputs are `predictions.npz` (`xyz_m`, `velocity_m_s`, `pressure_pa`) and
`report.json`. Geometry identity is verified by SHA-256. The checkpoint already
contains its frozen JacobiNet and RFF tensors; inputs are resolved from the CLI paths.
Selecting a different inlet requires its corresponding trained checkpoint.

## Reproduce Table 2

The [Hugging Face dataset](https://huggingface.co/datasets/Xi-UST/JacobiNet_hemodynamics)
is awaiting upload. After arranging the matched data as in
[data/README.md](../data/README.md), run:

```bash
python JacobiNetPINN_flowsolver/reproduce/evaluate.py --output-root outputs/flow_400
```

The evaluator recomputes velocity, pressure, STL-area-weighted pressure drop,
and native-wall-face WSS against condition-matched CFD samples. It checks
individual archived predictions/metrics and all 55 pooled Table 2 mean/SD cells.
Outputs include per-pair `result.json`, `all_results.json`, `table2_summary.json`,
`table2_comparison.json`, and `summary.json`. Exit status is nonzero for failures
or numerical mismatches. Replay tolerance is `rtol=1e-5`, `atol=1e-7`.

Use repeated `--case-id` and/or `--peak` for subsets. Subsets produce metrics
but do not claim full Table 2 reproduction. `--geometry-root` points to the case
directories; `--reference-root` contains `peak_0.144` through `peak_0.383`.
Alternatively, repeat `--reference-dir "0.144=/path/to/condition"`, where the
condition directory contains `cases/<case_id>/`.

This replays saved model predictions against existing CFD outputs. It does not
rerun Fluent, retrain the models, or reproduce the clinical cohort.

## Train

Run [train_jacobinet.py](train_jacobinet.py), then [train_pinn.py](train_pinn.py).
Both require CUDA and a new/empty output directory outside the inputs and code.
Training requires the sampling workbooks and case metadata, not just an STL.
Use each script's `--help` for the available arguments.

```bash
python JacobiNetPINN_flowsolver/train_pinn.py \
  --case-root synthetic_100/cases/04956 --case-id 04956 \
  --jacobinet-checkpoint JacobiNetPINN_flowsolver/weights/04956/jacobinet.pth \
  --inlet-peak-velocity-m-s 0.144 --scheduler-horizon-steps 10000 \
  --output-root outputs/train_04956_0144
```

Seed is 99. JacobiNet stops at hard-boundary RMSE below `1e-3`, capped at
100,000 steps. Base PINN training selects the lowest fixed-validation PDE score
within the chosen horizon without CFD labels. `--resume-checkpoint` resumes
the same physical condition; it is not a transfer-training command. The original
sequential transfer experiment runner and full optimizer/resume states for the
selected transfer weights are not included in this release. Consequently,
training the entire published sequence from scratch is not yet a packaged workflow.

The top-level [evaluate.py](evaluate.py) remains the strict evaluator for the
base trainer's output layout and declared CFD exports. It is not the entrypoint
for released `transfer_selected` weights; use `predict.py` or `reproduce/evaluate.py`.

## License

Project-owned code: [MIT](LICENSE), **Xi Chen, et al.** Dependencies retain their licenses.
