# Real-image segmentation and composite cache evaluation

Run real SAM segmentation and render 24 frames from each selected source cache on
CPU. Preview the separate RGB/mask conditioning buffers, plus a joint-rendered
reference and initial seed. No A100 or GEN3C diffusion checkpoint is required. Run all commands from
the repository root. CPU segmentation may take time.

## Try your own photos

Activate the CPU environment and install SAM as described below. For photo
input, install the pinned MoGe-2 inference dependencies in that environment:

```bash
python -m pip install "numpy==1.26.4" scipy matplotlib moderngl
python -m pip install --no-deps \
  "MoGe @ git+https://github.com/microsoft/MoGe.git@07444410f1e33f402353b99d6ccd26bd31e469e8" \
  "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183"
```

The first photo run downloads `Ruicheng/moge-2-vits-normal`. A preview-only
run needs neither the SAM checkpoint nor the example dataset. Pass one photo
with `--environment-image` for a depth check, or two for a composite:

```bash
python -m scripts.evaluate_real_cache_mvp \
  --environment-image /path/to/room.jpg --object-image /path/to/object.png \
  --output-dir outputs/my_photos
```

Use the 320 × 240 `object_input.png` to get the object's box and
`environment_input.png` to choose a destination base pixel.
In the corresponding `*_input_depth.png` files, black means invalid and
brighter valid pixels are farther away within that image.

```bash
python -m scripts.evaluate_real_cache_mvp \
  --environment-image /path/to/room.jpg --object-image /path/to/object.png \
  --box 80 40 220 200 --target-base 160 205 --object-height 80 \
  --output-dir outputs/my_photos
```

Replace the example coordinates with yours. The composite run needs the SAM
checkpoint below and writes `preview.gif` and `scene.json`. MoGe estimates
depth and camera intrinsics per image. The composite still uses your chosen
base pixel and height to establish placement across the two sources.

## 1. Activate the environment and install SAM

These commands use the repository's existing CPU PyTorch environment.

```bash
cd /home/linda/CS6672/GEN3C-Hacker-Project
source .venv/bin/activate

python -m pip install wheel iopath==0.1.10 huggingface-hub==0.29.2

SAM2_BUILD_CUDA=0 python -m pip install --no-deps --no-build-isolation \
  "SAM-2 @ git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
```

Disabling the optional CUDA extension follows
[SAM's installation instructions](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/INSTALL.md).

## 2. Download the model and two sample sequences

```bash
mkdir -p checkpoints

curl -fL \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt \
  -o checkpoints/sam2.1_hiera_tiny.pt

huggingface-cli download nvidia/GEN3C-Testing-Example \
  --repo-type dataset \
  --include "batch_0004/*" "batch_0008/*" \
  --local-dir datasets/gen3c_examples
```

The [GEN3C samples](https://huggingface.co/datasets/nvidia/GEN3C-Testing-Example/tree/main)
provide RGB, depth, geometry validity, and cameras. Geometry validity is separate
from the object mask produced by SAM. The script uses `batch_0004` for the
environment and `batch_0008` for the object source.

Override these defaults with `--environment-batch` and `--object-batch`. For
example, import the duck from `batch_0000` into `batch_0001`:

```bash
python -m scripts.evaluate_real_cache_mvp \
  --environment-batch batch_0001 \
  --object-batch batch_0000 \
  --box 138 36 222 204 \
  --target-base 160 220 \
  --object-height 100 \
  --output-dir outputs/duck_in_batch_0001
```

The box uses the 320 × 240 source preview coordinates. Inspect the segmentation
and placement in the output before adjusting the box, target base, or height.

## 3. Run the script to export input previews

```bash
python -m scripts.evaluate_real_cache_mvp
```

This saves the first frame of each sequence at 320 × 240:

- `outputs/real_cache_mvp/environment_input.png`
- `outputs/real_cache_mvp/object_input.png`

The driver is [scripts/evaluate_real_cache_mvp.py](../scripts/evaluate_real_cache_mvp.py).
It treats the destination image as the fixed environment and uses each source
camera as its local coordinate origin. You can exclude segmented objects from
that environment, import a new object, or combine both operations.

## 4. Choose objects to import or remove

Open `outputs/real_cache_mvp/object_input.png` in an image viewer. Find a box
around one recognizable object. Record `X1 Y1 X2 Y2`: top-left and bottom-right
pixel coordinates in this 320 × 240 preview, with the origin at the top-left.
For removal, choose boxes in `environment_input.png` instead. Box coordinates
must be ordered and within X = 0–319, Y = 0–239. Boxes prompt SAM to find object
silhouettes; they do not erase whole rectangles.

## 5. Segment, compose, and render

Import an object using `--box` (the existing behavior). Replace the example
coordinates below with your box:

```bash
python -m scripts.evaluate_real_cache_mvp --box 80 40 220 200
```

Remove an environment object **without importing anything**:

```bash
python -m scripts.evaluate_real_cache_mvp \
  --remove-environment-box 120 10 305 205 \
  --output-dir outputs/real_cache_mvp_removal
```

Combine removal with import, repeating the removal option for multiple objects:

```bash
python -m scripts.evaluate_real_cache_mvp \
  --remove-environment-box 0 60 156 168 \
  --remove-environment-box 200 60 280 180 \
  --box 179 92 232 212 \
  --target-base 235 225 \
  --object-height 160 \
  --output-dir outputs/real_cache_mvp_replacement
```

```bash
python -m scripts.evaluate_real_cache_mvp \
  --remove-environment-box 0 60 156 168 \
  --box 179 92 232 212 \
  --target-base 235 225 \
  --object-height 160 \
  --output-dir outputs/real_cache_mvp_replacement
```

To place the candle behind the foreground mushroom, reuse the saved scene
and increase its depth while preserving its initial screen position and size:

```bash
python -m scripts.evaluate_real_cache_mvp \
  --scene-spec outputs/real_cache_mvp_replacement/scene.json \
  --object-depth-multiplier 1.15 \
  --output-dir outputs/real_cache_mvp_behind_mushroom
```

`--object-depth-multiplier` also works with `--box`. Values above 1 move imported
sources farther away; values below 1 move them closer. The default 1 preserves
the existing placement. The environment and camera trajectory stay fixed.
Occlusion follows the saved depth geometry; increasing depth can hide the entire
object. Each saved-scene invocation multiplies that scene's current placement.

Removal segments the specified environment objects and leaves their positive
IDs unselected. Environment ID 0 contains the remaining confirmed pixels.
Removed regions become holes in RGB/depth/coverage; the script does not run
diffusion or reconstruct the hidden background. Inspect `environment_labels.png`
to verify SAM's mask. Empty removal predictions raise an error.

Removal-only runs load only `batch_0004`; they do not require the imported-object
dataset or a placement anchor. Camera travel uses the median valid input
environment depth as its scale. With an import, it continues to use placement
depth; `--target-base` and `--object-height` apply only to imports.

For a larger camera move with an imported object:

```bash
python -m scripts.evaluate_real_cache_mvp \
  --box 179 92 232 212 \
  --target-base 235 225 \
  --object-height 160 \
  --trajectory forward \
  --camera-travel 0.08 \
  --output-dir outputs/real_cache_mvp_forward
```

The script runs SAM, saves labels and prepared sources, places any imported object near
the destination camera's center of view using a simple depth-based scale and
translation, and renders a small lateral camera move by default (or a forward
move with `--trajectory forward`). Placement is a starting
point for visual review; it does not infer floor contact or physical support.

## 6. Review the output

Inspect the selected `--output-dir` (default `outputs/real_cache_mvp/`). Use a
fresh directory for each mode to avoid leftover artifacts from earlier runs:

- `environment_labels.png`: environment and removed-object segmentation overlay.
- `object_labels.png`: imported-object segmentation overlay, when importing.
- `preview.png`: labeled first-frame contact sheet; `preview.gif`: the same
  panels over the camera trajectory. Panels show each source buffer followed by
  the joint geometric reference.
- `buffer_000.gif`, and `buffer_001.gif` when importing: separate source
  animations. Sorted source IDs give buffer 0 = environment and buffer 1 = object.
- `rgb_<frame>_buffer_<index>.png`, `depth_<frame>_buffer_<index>.png`,
  `coverage_<frame>_buffer_<index>.png`: each source's RGB, depth, and validity.
- `render_<frame>.npz`: exact RGB `[1,1,N,3,H,W]`, depth `[1,1,N,H,W]`, and
  coverage `[1,1,N,1,H,W]` buffers. Here `N=1` for removal only, or `N=2` with
  an import; `H=240`, `W=320`.
- `joint_reference_<frame>.png`: joint reference recombined from visible source
  buffers, not a fused conditioning buffer or a diffusion prediction.
- `seed.npy`, `seed.png`: initial image-conditioning seed recombined from visible
  buffers, with exact normalized array shape `[1,3,1,H,W]`.
- `preview.json`: ordered source IDs, conditioning strategy, visibility policy,
  depth tolerance, frame count, and image dimensions.
- `scene.json`: saved composition and camera trajectory.
- `environment.npz`, optional `object.npz`, and `*_labels.npz/json`: reusable source artifacts.

For the MVP, check the object's silhouette, recognizability, placement, and
stability in its own buffer. All selected sources share a joint depth test;
only each pixel's winning source retains RGB, depth, and coverage. Inspect
occlusion holes in individual buffers and the recombined joint reference.
Placement transforms must establish consistent destination scale and position
for sources from unrelated scenes.
During actual generation, each RGB/mask buffer is encoded independently and
the latents are concatenated for diffusion. This CPU preview does not execute
that model or predict generated-video quality.

Coverage images show each source's holes, including gaps that a background
buffer could otherwise hide. Joint visibility does not itself fill these
gaps. Depth PNGs normalize independently per frame and buffer; use NPZ buffers
for numeric depth comparisons. RGB uses [-1,1], holes use RGB -1/depth 0, and
coverage is binary.

To regenerate previews from saved artifacts without loading SAM or segmenting
again, use a fresh output directory to avoid mixing old preview filenames:

```bash
python -m scripts.evaluate_real_cache_mvp \
  --scene-spec outputs/real_cache_mvp_forward/scene.json \
  --output-dir outputs/real_cache_mvp_forward_buffers
```

This renders every camera in the saved trajectory and uses its saved dimensions
and placement. Original inputs and label overlays remain in the source run's
directory. `--scene-spec` cannot be combined with import or removal boxes;
run segmentation again to change the selection masks. Normal GEN3C generation
also requires enough checkpoint buffer slots
for every selected source; this renderer-only preview does not enforce that
checkpoint limit.

CPU tests cover removal only, import only, combined edits, multiple removals,
and invalid or empty removal predictions. A real SAM 2.1 tiny removal-only run
with the sample environment and box `120 10 305 205` also produced the expected
hole across the 24-frame preview. Inspect segmentation quality for each new
selection; diffusion filling remains a separate validation step.
