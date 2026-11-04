# JacobiNet hemodynamics data

The dataset is available at
**[Xi-UST/JacobiNet_hemodynamics on Hugging Face](https://huggingface.co/datasets/Xi-UST/JacobiNet_hemodynamics)**.
It contains geometry, meshes and Fluent case files for 100 vessels and four flow conditions.

## Download and extract

Download [JacobiNet_hemodynamics_data.zip](https://huggingface.co/datasets/Xi-UST/JacobiNet_hemodynamics/resolve/32f593d8ad7fe657503bbebd272a33aa0e68b2cd/JacobiNet_hemodynamics_data.zip?download=true)
(approximately 11.16 GB) to the repository root. Extract it from that directory:

```bash
python -m zipfile -e JacobiNet_hemodynamics_data.zip .
```

The archive creates `data_opensource/`. Preserve the five-digit case IDs, including leading zeros.

```text
JacobiNet_hemodynamics/
|-- AttentionCNN_3Dreconstruction/
|-- JacobiNetPINN_flowsolver/
|-- RCA_generator/
|-- data_opensource/
|   |-- README.md
|   |-- manifest.json
|   |-- geometry/<case_id>/
|   |   |-- <case_id>.stl
|   |   `-- centerline_sections.npz
|   |-- mesh/<case_id>/
|   |   `-- MESH.msh
|   `-- simulation/<case_id>/
|       |-- MESH_0.144.cas.h5
|       |-- MESH_0.169.cas.h5
|       |-- MESH_0.209.cas.h5
|       `-- MESH_0.383.cas.h5
`-- data/README.md
```

There are **700 data files**: 100 STL files, 100 geometry NPZ files,
100 meshes and 400 Fluent case files. `manifest.json` records the case IDs,
relative paths, sizes and SHA-256 hashes. Open a `.cas.h5` file in Ansys Fluent
to load its mesh and solver settings and run the corresponding simulation.

## File verification

The archive SHA-256 is:

```text
98af591bab01635180bb4d1af16b275704a7ed11fc263ec3ff237ecb098e66a8
```

Check the downloaded archive with:

```bash
python -c "import hashlib; print(hashlib.file_digest(open('JacobiNet_hemodynamics_data.zip', 'rb'), 'sha256').hexdigest())"
```

The [weight manifest](../JacobiNetPINN_flowsolver/reproduce/manifest.json)
identifies the supplied checkpoints and their matching geometry. After installing
the [flow dependencies](../JacobiNetPINN_flowsolver/README.md#install), verify them with:

```bash
python JacobiNetPINN_flowsolver/reproduce/audit_weights.py --geometry-root data_opensource/geometry --output-root outputs/weight_audit
```

## Flow prediction

Use `data_opensource/geometry/<case_id>/centerline_sections.npz` with the same
case ID under `JacobiNetPINN_flowsolver/weights/`. The four conditions correspond
to these files:

| Fluent case file | Flow checkpoint |
|---|---|
| `MESH_0.144.cas.h5` | `pinn_0.144.pth` |
| `MESH_0.169.cas.h5` | `pinn_0.169.pth` |
| `MESH_0.209.cas.h5` | `pinn_0.209.pth` |
| `MESH_0.383.cas.h5` | `pinn_0.383.pth` |

See the [pointwise prediction example](../JacobiNetPINN_flowsolver/README.md#predict-at-physical-points)
for input coordinates, commands and output fields. For data stored elsewhere,
pass its geometry directory to `audit_weights.py --geometry-root` and its case
NPZ file to `predict.py --geometry`.
