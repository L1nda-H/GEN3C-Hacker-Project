# SV3D_p silhouettes for composite GEN3C

This experiment synthesizes object-only RGB views for target indices 1–120 of
a saved 121-frame scene. Frame 0 keeps its existing GEN3C seed and observed
coverage. Six SV3D_p calls each use 20 target angle pairs and the source photo
in slot 21. The two angles and the original target frame index travel together
when the views are sorted for the model.

## Setup

Run these blocks in order in the same Bash terminal on your GCP GPU VM.
They assume the repository is at `~/GEN3C-Hacker-Project` and the
`cosmos-predict1` Conda environment is already installed. For a fresh VM, use
the [GCP GEN3C setup](GCP_COMPOSITE_INFERENCE.md#0-first-time-setup-install-conda-and-gen3c-dependencies)
first.

### Install the SV3D worker

Create a separate environment for the worker. The commands use matching
[PyTorch CUDA 12.4](https://pytorch.org/get-started/previous-versions/) and
[xFormers](https://download.pytorch.org/whl/cu124/xformers/) wheels. They install
the packages the worker imports from Stability AI's inference code and use
rembg with ONNX Runtime on CPU for segmentation.

```bash
cd ~/GEN3C-Hacker-Project
nvidia-smi

mkdir -p checkpoints
export SV3D_REPO="$PWD/checkpoints/generative-models"
if [ ! -d "$SV3D_REPO/.git" ]; then
  git clone https://github.com/Stability-AI/generative-models.git "$SV3D_REPO"
fi
git -C "$SV3D_REPO" fetch origin e8cd657656fa5d61688191730d0e03242bf4ed44
git -C "$SV3D_REPO" checkout --detach e8cd657656fa5d61688191730d0e03242bf4ed44

conda create -y -n sv3d python=3.11 pip
conda activate sv3d
python -m pip install --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.6.0 torchvision==0.21.0 xformers==0.0.29.post3
python -m pip install \
  einops fsspec kornia==0.6.9 omegaconf==2.3.0 open-clip-torch==2.32.0 \
  pytorch-lightning==2.5.1 torchmetrics==1.7.1 safetensors sentencepiece \
  transformers==4.51.3 huggingface-hub==0.34.4 'rembg[cpu]==2.0.75'
python -m pip install --no-deps "$SV3D_REPO"
python -m pip check
```

Check that the worker can import the model and run xFormers on the GPU.

```bash
python - <<'PY'
import torch
from rembg import remove
from sgm.models.diffusion import DiffusionEngine
from sgm.modules.diffusionmodules.video_model import VideoUNet
from xformers.ops import memory_efficient_attention

assert torch.cuda.is_available(), "CUDA is unavailable in the sv3d environment"
x = torch.randn(1, 8, 1, 64, device="cuda", dtype=torch.float16)
memory_efficient_attention(x, x, x)
torch.cuda.synchronize()
print(torch.cuda.get_device_name(0), "SV3D imports and xFormers CUDA OK")
PY
```

### Download the checkpoint and return to GEN3C

Sign in to Hugging Face in your browser and accept the terms on the
[SV3D model page](https://huggingface.co/stabilityai/sv3d). When prompted by
`hf auth login`, use a read token from the same account.

```bash
hf auth whoami || hf auth login
hf download stabilityai/sv3d sv3d_p.safetensors --local-dir "$PWD/checkpoints"
export SV3D_CHECKPOINT="$PWD/checkpoints/sv3d_p.safetensors"
test -s "$SV3D_CHECKPOINT"
export SV3D_PYTHON="$CONDA_PREFIX/bin/python"

conda activate cosmos-predict1
export CUDA_HOME="$CONDA_PREFIX"
```

Keep the `SV3D_*` exports in the terminal where you run the commands below.
OpenCLIP and rembg may download their pretrained weights on first use.

## Prepare the duck scene

Run these steps from the repository root in `cosmos-predict1`, with the
`SV3D_*` exports from setup. For a new duck scene, prepare it first. To reuse
an existing scene, set `duck_output` to its original `--output-dir` (for
example, `outputs/duck_example_of_fm`) and skip the preparation command.

```bash
python scripts/composite_examples/run_duck.py --prepare-only \
  --output-dir outputs/duck_sv3d_demo
```

If you want a different camera path, pass `--camera-path` during preparation so
both stages use the same saved `scene_121.json`.

## Synthesize and inspect

Run the SV3D preprocessing module to synthesize RGB, segment the object, and
align the masks. It launches the model worker in `SV3D_PYTHON`.

```bash
python -m scripts.composite_examples.sv3d \
  --scene-spec "$duck_output/duck/inputs/scene_121.json" \
  --output-dir "$duck_output/duck/sv3d" \
  --backface-culling --filter-points-threshold 0.05
```

`--plan-only` writes the source crop and all six angle lists without GPU
inference. Check the turn direction on the generated views. If it is reversed,
run with `--azimuth-direction -1` and a new output directory. Use `--source-id`
and `--instance-id` when the scene has more than one selected object.
`--alignment-device cuda` enables GPU cache rendering during alignment.

`raw/` holds the 120 lossless RGB outputs and foreground masks. `aligned/`
holds target-resolution RGBA cutouts and per-frame NPZ masks. Open
`$duck_output/duck/sv3d/aligned/preview_object.gif` to inspect the extra
coverage in orange before generation. Frame 0 has only a coverage record.
`--align-only` recalculates alignment with existing raw results. An interrupted
model run can resume in the same output directory with the same plan.

Alignment uses the projected object center, the target camera’s projected up
direction, and a size estimate based on the source crop, focal lengths, and
camera depth. A bounded translation aligns the silhouette with the observed
coverage. Sparse coverage never sets the silhouette’s size. The fit is an
approximation, especially for close views, and the six synthesis batches may
show discontinuities at their boundaries.

## Use the masks in GEN3C

```bash
python scripts/composite_examples/run_duck.py --generate-only \
  --sv3d-mask-dir "$duck_output/duck/sv3d" \
  --backface-culling --filter-points-threshold 0.05 \
  --output-dir "$duck_output"
```

The runner writes `$duck_output/duck/duck.mp4`. Pass the SV3D output root to
`--sv3d-mask-dir`. It contains `plan.json`, `alignment.json`, and `aligned/`.
Use the same saved scene, backface-culling setting, and depth threshold as
the alignment run. The default alignment run enables backface culling.
GEN3C uses the additional silhouette area to clear environment conditioning.
The RGB cutouts are available for inspection and never passed as observed
conditioning. With a foreground obstacle, inspect the additional area before
generation because the existing mask application clears environment-owned
pixels wherever the silhouette predicts missing object coverage.

## Other prepared demo scenes

Cat, Creature, and Bird use their own runners for preparation and the composite
CLI for generation with SV3D masks. For example, run the Creature demo with:

```bash
creature_output=outputs/creature_sv3d_demo
python scripts/composite_examples/run_creature.py --prepare-only \
  --output-dir "$creature_output"

creature_scene="$creature_output/creature/inputs/scene_121.json"
creature_masks="$creature_output/creature/sv3d"
python -m scripts.composite_examples.sv3d \
  --scene-spec "$creature_scene" --output-dir "$creature_masks" \
  --backface-culling --filter-points-threshold 0.05

python -m cosmos_predict1.diffusion.inference.gen3c_composite \
  --scene_spec "$creature_scene" --sv3d-mask-dir "$creature_masks" \
  --backface-culling --filter_points_threshold 0.05 \
  --checkpoint_dir "${CHECKPOINT_DIR:-checkpoints}" \
  --prompt "A small furry fantasy creature with pointed ears paws at the blanket beside a sleeping woman." \
  --height 704 --width 1280 --num_video_frames 121 --fps 24 \
  --offload_diffusion_transformer --offload_tokenizer \
  --offload_text_encoder_model --offload_guardrail_models \
  --video_save_folder "$creature_output/creature" --video_save_name creature_sv3d
```

For Cat or Bird, substitute that demo's prepared scene and prompt. If the scene
contains multiple selected objects, pass `--source-id` and `--instance-id` to
the preprocessing module to choose the object whose missing coverage to predict.
