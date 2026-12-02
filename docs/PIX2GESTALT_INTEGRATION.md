# Pix2gestalt for composite GEN3C

Pix2gestalt uses the isolated target-view RGB render and its coverage mask to
predict an amodal silhouette. It runs headlessly with the upstream checkpoint.
The cache coverage supplies the visible mask automatically. GEN3C uses the
predicted extra area to clear environment conditioning before diffusion.

## Setup

Install the [upstream pix2gestalt inference dependencies](https://github.com/cvlab-columbia/pix2gestalt#installation)
in a separate Python 3.9 environment. The upstream project pins older PyTorch
and Lightning releases. From the GEN3C repository root, with Conda available:

```bash
git clone https://github.com/cvlab-columbia/pix2gestalt.git checkpoints/pix2gestalt
conda create -y -n pix2gestalt python=3.9 'pip<24.1'
conda run -n pix2gestalt python -m pip install 'numpy==1.23.5' 'huggingface-hub<0.26' \
  -r checkpoints/pix2gestalt/pix2gestalt/requirements.txt
conda run -n pix2gestalt python -m pip install \
  git+https://github.com/CompVis/taming-transformers.git git+https://github.com/openai/CLIP.git
export PIX2GESTALT_REPO="$PWD/checkpoints/pix2gestalt"
export PIX2GESTALT_PYTHON="$(conda run -n pix2gestalt python -c 'import sys; print(sys.executable)')"
```

Download the [released epoch 5 checkpoint](https://huggingface.co/cvlab/pix2gestalt-weights/blob/main/epoch%3D000005.ckpt)
to `checkpoints/epoch=000005.ckpt` or set `PIX2GESTALT_CHECKPOINT` to the
downloaded file for the demo runners. The checkpoint is about 15.5 GB on disk.
The upstream model loads OpenAI CLIP ViT-L/14 and downloads its weights on the
first run if they are absent from the CLIP cache. The inference worker uses the
same CUDA device as the composite run. Check GPU memory with a mask-only
preview before running both models together.

## Preview and generation

Run from the GEN3C Python environment with the exports above in the same shell.
Use the existing output directory of a prepared scene to reuse it.

```bash
python scripts/composite_examples/run_duck.py --mask-only \
  --output-dir outputs/duck_example
python scripts/composite_examples/run_duck.py --generate-only \
  --output-dir outputs/duck_example
```

Mask previews save per-frame arrays and per-object GIFs under
`pix2gestalt_preview/`. In the GIF, cyan is observed and orange is predicted
missing coverage. The generation review saves candidate missing pixels and the
subset actually cleared from the environment. Both modes run one completion
per visible object and target frame.

The direct composite CLI enables the model with `--pix2gestalt-checkpoint PATH`.
It accepts `--pix2gestalt-steps` and `--pix2gestalt-seed`, which default to
50 DDIM steps and seed 0. `--outline-fill` selects an alternative to the
checkpoint. The direct CLI can combine either predictor with
`--foreground-masking`.

## Mask extraction

The adapter crops a square around observed coverage with room for expansion,
then resizes the RGB and visible mask to 256 × 256. It extracts a silhouette
from pix2gestalt's white-background completion using the upstream grayscale
threshold, maps it back to target coordinates, and keeps components supported by
observed coverage. The composite path keeps all observed coverage and uses only
the additional area to clear pixels owned by the environment.

This is a per-frame amodal estimate. A camera move that exposes a previously
unseen surface can leave gaps outside the model's predicted silhouette. Compare
the side and rear frames in the mask preview before evaluating generated video.
