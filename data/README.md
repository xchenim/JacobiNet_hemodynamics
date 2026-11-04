# JacobiNet hemodynamics data

Dataset location: **[Xi-UST/JacobiNet_hemodynamics on Hugging Face](https://huggingface.co/datasets/Xi-UST/JacobiNet_hemodynamics)**.

**Upload pending.** The repository is currently a placeholder according to the
release plan. The layouts below describe the inputs needed for reproduction
after upload; they do not imply that the files are already downloadable.
This `data/` folder contains instructions, not the simulation dataset.

## Required layout

Extract the data beside the code packages, preserving five-digit case IDs:

```text
JacobiNet_hemodynamics/
|-- AttentionCNN_3Dreconstruction/
|-- JacobiNetPINN_flowsolver/
|-- RCA_generator/
|-- synthetic_100/
|   |-- manifest.json
|   |-- checksums.csv
|   `-- cases/<case_id>/
|       |-- case_metadata.json
|       |-- centerline_sections.npz
|       |-- train_1e-4.xlsx
|       |-- post_5e-4.xlsx
|       |-- projections/           # retain all reconstruction inputs
|       `-- geometry/
|           |-- inlet.stl
|           `-- outlet.stl
|-- evaluation/
|   `-- peak_<velocity>/cases/<case_id>/
|       |-- evaluation_arrays.npz
|       `-- cfd_wall_faces.npz
`-- data/README.md
```

The four `peak_<velocity>` directories are `peak_0.144`, `peak_0.169`,
`peak_0.209`, and `peak_0.383`. Preserve the complete `synthetic_100` case
directories and their manifest/checksums for reconstruction and training;
the tree lists only the principal inputs. Flow replay requires the geometry
NPZ, inlet/outlet STL files, and the two evaluation NPZ files per condition.

## Conditions and verification

| Evaluation directory | Flow checkpoint |
|---|---|
| `peak_0.144` | `pinn_0.144.pth` |
| `peak_0.169` | `pinn_0.169.pth` |
| `peak_0.209` | `pinn_0.209.pth` |
| `peak_0.383` | `pinn_0.383.pth` |

[The release manifest](../JacobiNetPINN_flowsolver/reproduce/manifest.json)
records exact sizes and SHA-256 hashes for the weights, geometry, and
matched evaluation arrays. It also records CFD pressure-drop references
and the pooled Table 2 values. The evaluator verifies these identities before
calculating metrics. It reads neither machine-specific paths inside weights
nor local paths from the original experiment logs.

`evaluation_arrays.npz` contains physical sample coordinates (`points_physical`,
with Cartesian xyz in metres in its first three columns), matched CFD
velocity/pressure, CFD axial velocity, and archived PINN predictions for replay
comparison. `cfd_wall_faces.npz` contains `centroid_m`, `unit_normal`, `area_m2`,
and `cfd_wss_pa`. All fields must originate from the corresponding inlet condition.

Geometry, meshes and Fluent `.cas.h5` setup files alone are insufficient for
Table 2 replay: include the matched CFD samples and wall-face references above.
Original `.dat.h5` solutions may also be distributed for independent CFD checks;
the replay script does not launch Fluent or regenerate CFD.

## Commands

The [flow README](../JacobiNetPINN_flowsolver/README.md) documents dependency
installation, dataset-free weight verification, pointwise inference and full
replay. The [reconstruction README](../AttentionCNN_3Dreconstruction/README.md)
documents the paired-projection inputs. For data stored elsewhere, flow replay
accepts `--geometry-root`, `--reference-root`, and repeated
`--reference-dir PEAK=PATH` overrides.
