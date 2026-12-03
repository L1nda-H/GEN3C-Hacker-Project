# C2F-Seg for composite GEN3C

The composite pipeline uses Amazon Science’s MOViD-A video model. For each
selected object, the model takes sequences of isolated target-view RGB renders
and their visible coverage masks. The existing coverage supplies the visible
mask automatically. The adapter returns a silhouette for each render in target
pixel coordinates.

## Setup

Run from the GEN3C repository root in the existing CUDA-enabled GEN3C
environment. The adapter imports the upstream inference components in that
environment. It needs the two published weights and the upstream source and
configs. It does not load the MOViD-A dataset or launch a separate distributed
job.

```bash
git clone https://github.com/amazon-science/c2f-seg.git checkpoints/c2f-seg
git -C checkpoints/c2f-seg checkout 817d656281b92f7f3d457b0937501b5ad162ffcc
mkdir -p checkpoints/c2f-seg-movid
for file in c2f_seg_MOViD_A.pth vqgan_MOViD_A.pth; do
  curl -fL --retry 2 "https://data.dgl.ai/dataset/C2F-Seg/$file" \
    -o "checkpoints/c2f-seg-movid/$file"
done
```

If you already have the MOViD-A weights, put both files under the same
directory with the names shown above. By default the adapter reads the YAML
configs from the upstream checkout. Files named `c2f_seg_MOViD_A.yml` and
`vqgan_MOViD_A.yml` in the checkpoint directory override those defaults.

Set `C2F_SEG_REPO` or `C2F_SEG_CHECKPOINT_DIR` if you use different locations.
The weights' URLs are listed in the
[upstream download script](https://github.com/amazon-science/c2f-seg/blob/817d656281b92f7f3d457b0937501b5ad162ffcc/download.sh).
The integration expects the released video checkpoint. Image checkpoints such
as KINS and COCOA have different architectures.

## Preview and generation

Point the demo at an existing prepared output directory to reuse the scene.

```bash
python scripts/composite_examples/run_duck.py --mask-only \
  --output-dir outputs/duck_example
python scripts/composite_examples/run_duck.py --generate-only \
  --output-dir outputs/duck_example
```

The mask-only run saves per-frame arrays and a per-object GIF under
`c2f_seg_preview/`. Cyan is rendered coverage and orange is additional
predicted object area. Generation saves the same predictions and the
subset of pixels cleared from the environment conditioning.

On the direct composite CLI, use `--c2f-seg-checkpoint-dir PATH` to enable C2F-Seg
and `--c2f-seg-seed` to reproduce its mask sampling (default 42).
`--outline-fill` is an alternative to C2F-Seg. The direct CLI can also enable
`--foreground-masking` alongside either predictor.

## Mask coordinates and limits

Each 24-frame clip uses crops derived from the visible object bounds with room
for expansion. Crop sizes share a scale across the clip. A short final clip
repeats its last input frame to reach 24, and padded outputs are discarded.
Frames with empty coverage contribute no mask because there is no reliable
crop location. The decoder combines the coarse and refined predictions and
maps them back to the target frame. Observed coverage is preserved.

C2F-Seg supplies an amodal silhouette from RGB and visible coverage. It makes
no new geometry. The pipeline clears environment conditioning under the
predicted extra area, and GEN3C supplies the final video appearance. The model
was trained on MOViD-A, so how much of the duck’s unseen back it can recover
should be judged from the mask preview and generated video.
