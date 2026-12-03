# SV3D_p silhouettes for composite GEN3C

This experiment synthesizes object-only RGB views for target indices 1–120 of
a saved 121-frame scene. Frame 0 keeps its existing GEN3C seed and observed
coverage. Six SV3D_p calls each use 20 target angle pairs and the source photo
in slot 21. The two angles and the original target frame index travel together
when the views are sorted for the model.

## Setup

Follow [Stability AI’s installation instructions](https://github.com/Stability-AI/generative-models#installation)
in a separate CUDA-enabled Python environment. Put that checkout in
`checkpoints/generative-models` or export `SV3D_REPO`. Install
`rembg[cpu]` in the same environment for foreground segmentation and set
`SV3D_PYTHON` to that environment’s Python executable.

Download [`sv3d_p.safetensors`](https://huggingface.co/stabilityai/sv3d) to
`checkpoints/sv3d_p.safetensors` or set `SV3D_CHECKPOINT` to its path. Access to
the weights requires accepting the model terms. OpenCLIP and rembg may download
their own pretrained weights on first use.

## Synthesize and inspect

Run the command in the GEN3C environment. It launches the model worker in
`SV3D_PYTHON`. Point it at the saved duck scene.

```bash
python -m scripts.composite_examples.sv3d \
  --scene-spec outputs/duck_example_of_fm/duck/inputs/scene_121.json \
  --output-dir outputs/duck_example_of_fm/duck/sv3d \
  --filter-points-threshold 0.05
```

`--plan-only` writes the source crop and all six angle lists without GPU
inference. Check the turn direction on the generated views. If it is reversed,
run with `--azimuth-direction -1` and a new output directory. Use `--source-id`
and `--instance-id` when the scene has more than one selected object.
`--alignment-device cuda` enables GPU cache rendering during alignment.

`raw/` holds the 120 lossless RGB outputs and foreground masks. `aligned/`
holds target-resolution RGBA cutouts, per-frame NPZ masks, and a GIF where
orange is predicted missing coverage. Frame 0 has only a coverage record.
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
  --sv3d-mask-dir outputs/duck_example_of_fm/duck/sv3d \
  --backface-culling --filter-points-threshold 0.05 \
  --output-dir outputs/duck_example_of_fm
```

Use the same saved scene, backface-culling setting, and depth threshold as
the alignment run. The default alignment run enables backface culling.
GEN3C uses the additional silhouette area to clear environment conditioning.
The RGB cutouts are available for inspection and never passed as observed
conditioning. With a foreground obstacle, inspect the additional area before
generation because the existing mask application clears environment-owned
pixels wherever the silhouette predicts missing object coverage.
