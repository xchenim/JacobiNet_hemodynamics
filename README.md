# JacobiNet hemodynamics

Research code for three-dimensional coronary reconstruction and physics-informed
blood-flow modeling.

## Papers

This repository accompanies the blood-flow modeling paper below and builds on
the JacobiNet coordinate-transform methodology:

1. **Blood-flow modeling paper**:
   *Physics-Informed Hemodynamic Modeling for Data-Free Prediction and Sparse-Data Assimilation*.
   Xi Chen et al., 2026.
2. **JacobiNet methodology paper (JCP)**:
   [Solved in unit domain: JacobiNet for differentiable coordinate-transformed PINNs](https://doi.org/10.1016/j.jcp.2026.115074).
   Xi Chen et al., *Journal of Computational Physics*, 563, 115074, 2026.

If you use this code in your research, please **cite both papers**.
See [Citation](#citation) for the BibTeX entries.

## Overview

<p align="justify">
<img src="assets/overview.png" alt="Coronary stenosis assessment and the proposed angiography-to-hemodynamics framework"><br>
Figure 1. <strong>Coronary stenosis assessment and the proposed framework.</strong>
<strong>(a)</strong> Pressure-wire FFR measurement. <strong>(b)</strong> Dual-view angiography.
<strong>(c)</strong> Patient-specific 3D reconstruction, hemodynamic modeling, FFR estimation,
and virtual stent assessment (<strong>17.2 ± 0.68 min/patient</strong>).
</p>

<p align="justify">
<img src="assets/architecture.png" alt="Architecture of the proposed learning-based framework for coronary geometry reconstruction and hemodynamic modeling"><br>
Figure 2. <strong>Architecture of the proposed framework for coronary geometry reconstruction and hemodynamic modeling.</strong>
</p>

## Code packages and data

| Resource | Purpose |
|---|---|
| [AttentionCNN_3Dreconstruction](AttentionCNN_3Dreconstruction/README.md) | Reconstruct vessel coordinates and radii from paired projection images. |
| [JacobiNetPINN_flowsolver](JacobiNetPINN_flowsolver/README.md) | Train and evaluate JacobiNet coordinates and the physics-informed flow model. |
| [RCA_generator](RCA_generator/README.md) | Generate synthetic single-RCA geometry and paired projection images. |
| [JacobiNet_hemodynamics dataset](https://huggingface.co/datasets/Xi-UST/JacobiNet_hemodynamics) | Geometry, meshes and Fluent case files for 100 vessels. See [download and setup](data/README.md). |

The model packages include pretrained weights, inference tools and training code.
See each package README for the tested environment, installation, inputs, outputs,
and training commands.

The release includes **100 JacobiNet checkpoints and 400 flow checkpoints**,
covering 100 geometries and four flow conditions.

## Download

The AttentionCNN checkpoint uses Git LFS. Clone the repository and fetch its
weights, then run commands from the `JacobiNet_hemodynamics` directory:

```bash
git lfs install
git clone https://github.com/xchenim/JacobiNet_hemodynamics.git
cd JacobiNet_hemodynamics
git lfs pull
```

## Use the published data

Download and extract `JacobiNet_hemodynamics_data.zip` using the
[data setup instructions](data/README.md). The archive creates
`data_opensource/`, with `geometry/`, `mesh/` and `simulation/` subdirectories.
Install the dependencies in the relevant package README, then verify the weights
against the supplied geometry:

```bash
python JacobiNetPINN_flowsolver/reproduce/audit_weights.py --geometry-root data_opensource/geometry --output-root outputs/weight_audit
```

The [flow inference example](JacobiNetPINN_flowsolver/README.md#predict-at-physical-points)
predicts velocity and pressure at coordinates in a supplied vessel. The
[reconstruction example](AttentionCNN_3Dreconstruction/README.md#generated-example)
uses a synthetic sample produced by [RCA_generator](RCA_generator/README.md).
Use new output directories outside the code and input data.

## License scope

The [MIT license](LICENSE), attributed to **Xi Chen, et al.**, applies to authorized
project-owned code. Dependencies retain their licenses.

`RCA_generator` adapts the upstream vessel generator accompanying Iyer et al.,
*A multi-stage neural network approach for coronary 3D reconstruction from
uncalibrated X-ray angiography images*. Its inherited code and control-point
assets retain academic/non-commercial terms. See its [license scope](RCA_generator/LICENSE)
and [third-party notices](RCA_generator/NOTICE.md). The repository must not be
treated as entirely MIT-licensed.

## Citation

If you use this code in your research, please cite both papers below.

### 1. Blood-flow modeling

```bibtex
@misc{chen2026hemodynamic,
  title         = {Physics-Informed Hemodynamic Modeling for Data-Free Prediction and Sparse-Data Assimilation},
  author        = {Chen, Xi and Yang, Jianchuan and Li, Hongde and He, Guangxin
                   and Ye, Qiuyu and Luo, Qiang and Chen, Mao and Hu, Wenqi},
  year          = {2026}
}
```

### 2. JacobiNet methodology (JCP)

```bibtex
@article{chen2026jacobinet,
  title   = {Solved in unit domain: {JacobiNet} for differentiable coordinate-transformed {PINNs}},
  author  = {Chen, Xi and Yang, Jianchuan and Zhang, Junjie and Yang, Runnan
             and Liu, Xu and Wang, Hong and Zheng, Tinghui and Ren, Ziyu and Hu, Wenqi},
  journal = {Journal of Computational Physics},
  volume  = {563},
  pages   = {115074},
  year    = {2026},
  doi     = {10.1016/j.jcp.2026.115074},
  url     = {https://doi.org/10.1016/j.jcp.2026.115074}
}
```

[CITATION.cff](CITATION.cff) records the blood-flow modeling paper as the preferred
citation and the JCP methodology paper as a related reference.
For the generator's upstream attribution, see the [RCA package README](RCA_generator/README.md).
