# AttentionCNN 3D reconstruction

Reconstruct 12 ordered `(x, y, z, radius)` points in metres from paired
128 x 128 relative distance-transform images. MSCBAM combines CBAM with
multiscale radius pooling. The pretrained checkpoint is
[weights/attentioncnn.pt](weights/attentioncnn.pt), distributed through Git LFS.

## Install

Python 3.12. Run from the repository root:

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r AttentionCNN_3Dreconstruction/requirements.txt
```

For CPU inference, install the CPU PyTorch wheels using the `cpu` wheel index.

## Generated example

Generate one synthetic example with [RCA_generator](../RCA_generator/README.md),
then run the pretrained model on it:

```bash
python -m pip install -r RCA_generator/requirements.txt
python RCA_generator/main.py --output-root outputs/reconstruction_demo_data --count 1 --seed 99 --split test
python AttentionCNN_3Dreconstruction/predict.py --checkpoint AttentionCNN_3Dreconstruction/weights/attentioncnn.pt --dataset-root outputs/reconstruction_demo_data --split test --output-dir outputs/reconstruction_demo_prediction --device cpu --batch-size 1 --num-workers 0 --no-bf16 --no-tf32
```

Use new output directories for each run. The prediction command verifies the
checkpoint architecture and SHA-256, then writes `predictions.npz`, per-case
metrics and a summary. The generated example demonstrates the input format
and inference workflow.

## Custom data and training

[dataset.py](dataset.py) defines the paired-image and geometry-label formats
for a dataset split. [predict.py](predict.py) provides prediction and evaluation
for prepared datasets; use `--help` to inspect its options.

[train.py](train.py) provides two-stage training and validation-based selection.
Prepare separate training and validation splits and normalization statistics;
use `python AttentionCNN_3Dreconstruction/train.py --help` for the arguments.

## License

Project-owned code: [MIT](LICENSE), **Xi Chen, et al.** Dependencies retain their licenses.
