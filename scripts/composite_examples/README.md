# Composite GEN3C examples

Activate the configured GPU environment from
[GCP_COMPOSITE_INFERENCE.md](../../docs/GCP_COMPOSITE_INFERENCE.md), then run:

```bash
conda activate cosmos-predict1
export CUDA_HOME="$CONDA_PREFIX"
python scripts/composite_examples/run_duck.py \
  --filter-points-threshold 0.05 --output-dir outputs/duck_example
python scripts/composite_examples/run_cat.py \
  --filter-points-threshold 0.05 --output-dir outputs/cat_example
python scripts/composite_examples/run_creature.py \
  --filter-points-threshold 0.05 --output-dir outputs/creature_example
```

Bird starts from an existing bird composite scene from the
[MVP driver](../evaluate_real_cache_mvp.py). Set `--scene-spec` to that scene's JSON.
Prepare the camera path once, then generate with filtering enabled.

```bash
python scripts/composite_examples/run_bird.py --prepare-only \
  --scene-spec outputs/bird_in_flowers/scene.json \
  --camera-path scripts/composite_examples/trajectories/bird_front.json \
  --output-dir outputs/bird_in_flowers/orbit
python scripts/composite_examples/run_bird.py --generate-only \
  --filter-points-threshold 0.05 --output-dir outputs/bird_in_flowers/orbit
```

`--filter-points-threshold 0.05` enables the original GEN3C single-image depth
filter. It rejects source points whose 5 × 5 depth range reaches 5% of the local
mean. Smaller values reject more points. The default `1.0` disables filtering.
The flag applies to generation and mask previews. You can reuse prepared
scenes when changing it. CPU preparation previews use the original geometry.

All four runners accept `--prepare-only`, `--generate-only`, `--mask-only`,
and `--output-dir`. For example:

```bash
.venv/bin/python scripts/composite_examples/run_duck.py \
  --prepare-only --output-dir outputs/duck_example
```

Duck, Cat, and Creature run SAM segmentation, labeled source/cache persistence,
placement, 24-frame CPU previews, conversion to a 121-camera trajectory at
704 × 1280, and GEN3C diffusion for its example. They use the existing
[MVP driver](../evaluate_real_cache_mvp.py) and follow
[REAL_CACHE_MVP_EVALUATION.md](../../docs/REAL_CACHE_MVP_EVALUATION.md) and the
GCP guide. They expect dependencies, example batches, SAM tiny weights, and GEN3C
checkpoints to be installed already. Each uses all four offload flags and disables
guardrails, matching the GCP guide's inference command. Downloads and environment
installation remain the setup steps in those guides.

By default, generation in all four demos uses pix2gestalt to mark predicted
missing object coverage as unknown in the GEN3C conditioning. Set up the
separate inference environment and checkpoint before running generation or
mask previews. CPU preparation uses the existing setup.
[Pix2gestalt setup](../../docs/PIX2GESTALT_INTEGRATION.md)

Use `--mask-only` to inspect the masks before GEN3C video generation.

```bash
python scripts/composite_examples/run_duck.py --mask-only \
  --filter-points-threshold 0.05 --output-dir outputs/duck_example
python scripts/composite_examples/run_cat.py --mask-only \
  --filter-points-threshold 0.05 --output-dir outputs/cat_example
python scripts/composite_examples/run_creature.py --mask-only \
  --filter-points-threshold 0.05 --output-dir outputs/creature_example
python scripts/composite_examples/run_bird.py --mask-only \
  --filter-points-threshold 0.05 --output-dir outputs/bird_in_flowers/orbit
```

This mode reuses a prepared scene when available, or prepares one on the first
run. It accepts `--camera-path` and requires CUDA for pix2gestalt. Look in
`<output-dir>/<demo>/pix2gestalt_preview/` for per-object GIFs and full-resolution
per-frame masks. Bird writes directly to `<output-dir>/pix2gestalt_preview/`.
Cyan shows observed object pixels. Orange shows predicted missing pixels.

To preview enclosed gaps from the isolated object render, use `--outline-fill`.
Add `--foreground-masking` to also clear environment coverage behind source
depth edges, or use it on its own to inspect that check separately.

```bash
python scripts/composite_examples/run_duck.py --mask-only --outline-fill \
  --filter-points-threshold 0.05 --output-dir outputs/duck_example
python scripts/composite_examples/run_duck.py --generate-only --outline-fill --foreground-masking \
  --filter-points-threshold 0.05 --output-dir outputs/duck_example
```

Either flag selects a mode that runs without pix2gestalt. All four runners
accept both flags. The outline preview saves per-object GIFs under
`occlusion_preview/` in the demo directory. The foreground preview saves
`foreground_*.npz` masks there. Both methods mark target pixels as unknown for
GEN3C when the environment owns their conditioning.

Use `--backface-culling` for mask previews or generation to hide object surfaces
viewed from the opposite side of their source camera. This affects both the
isolated object render used by the mask predictor and the joint conditioning
render. Preview directories end in `_culled` when the flag is enabled so you can
compare against the default preview. For a raw CPU render of a saved scene,
pass `--backface-culling` to `python -m scripts.evaluate_real_cache_mvp` with
`--scene-spec` and a separate `--output-dir`.

For pose-conditioned novel-view masks, see [Run the duck demo with SV3D_p](#run-the-duck-demo-with-sv3d_p).

| Case | Composition | Placement in 320 × 240 preview |
| --- | --- | --- |
| `duck` | Duck body from `batch_0000` in `batch_0001` | Feet excluded; body height 120 pixels (half the image); lowest body pixels anchored to the measured water surface at (160, 204), with no foreground depth offset |
| `cat` | Cat from `batch_0002` in `batch_0007`, plus candle from `batch_0008` | Smaller cat on tabletop at man's anatomical right / image-left; base (115, 216), height 100; depth multiplier 0.95 puts it in front of the man and behind the monitor; handheld camera replaced with the lit candle and wax puddle |
| `creature` | Creature from `batch_0008` in the bed of `batch_0002` | Select creature rather than candle; base (113, 178), height 145; segment and exclude the original cat |

```bash
CANDLE_BOX='163 94 240 218' CAMERA_REMOVE_BOX='139 164 186 226' \
  python scripts/composite_examples/run_cat.py --filter-points-threshold 0.05
```

`CANDLE_BOX` refers to `batch_0008`; `CAMERA_REMOVE_BOX` refers to `batch_0007`.
Both use XYXY coordinates in the 320 × 240 source previews. Positive candle
points inside `run_cat.py` help SAM include the flame and wide wax base.

Duck, Cat, and Creature each read a bundled numeric camera trajectory:
[`creature.json`](trajectories/creature.json), [`duck.json`](trajectories/duck.json),
or [`cat.json`](trajectories/cat.json). These contain fixed absolute poses for
each demo. Camera movement is independent of scene geometry;
changing placement does not retarget or rescale the trajectory.

Each path eases away from the original seed camera and finishes at a rear
three-quarter view, aimed at the placed object.

| Demo | Camera move |
| --- | --- |
| Cat | Approaches the table and arcs to the right behind the cat |
| Creature | Rises as it arcs to the left behind the creature |
| Duck | Descends toward the waterline and arcs to the right behind the duck |

Pass a different poses-only file with `--camera-path my_camera.json`. Preparation
saves that JSON as `inputs/camera_path.json` and samples it for both the 24-frame
preview and 121-frame generation scene. `--generate-only` uses saved scene matrices;
adding `--camera-path` writes an override scene for that generation. For Bird,
apply camera changes with `--prepare-only` before running `--generate-only`.
To use a revised bundled path with an already prepared scene, pass
`--camera-path scripts/composite_examples/trajectories/<demo>.json`.
`CAMERA_DOLLY_FORWARD` and `CAMERA_DOLLY_SIDEWAYS` are no longer read.

For CPU preparation and later GPU generation in the same output directory:

```bash
.venv/bin/python scripts/composite_examples/run_duck.py \
  --prepare-only --output-dir outputs/duck_example

# On the GPU machine, in the configured GEN3C environment:
python scripts/composite_examples/run_duck.py \
  --generate-only --filter-points-threshold 0.05 --output-dir outputs/duck_example
```

Scene JSON stores absolute source artifact paths. If moving prepared outputs to
another machine, keep the same absolute paths or update `prepared_path` and
`labels_path` in `inputs/scene_121.json` for each case.

Use the corresponding script to run each composition. `camera_path.py` loads
and samples poses. Each demo script defines its own boxes, placement,
preparation, trajectory conversion, prompt, and diffusion invocation.
Run each script with your chosen Python executable; `CHECKPOINT_DIR` chooses the diffusion
checkpoint root (SAM stays at `checkpoints/sam2.1_hiera_tiny.pt`, as in the MVP).
`CAT_DEPTH_MULTIPLIER` adjusts monitor occlusion while preserving initial size
and position. `REMOVE_BED_CAT=0` keeps the original cat if desired. Set these
placement controls during preparation. `SEED`, `NUM_STEPS`, and `GUIDANCE`
configure diffusion (defaults: 1, 35, 1). Adjust segmentation boxes/base/height in
the script's `prepare()` function and prepare again for other placements.

Outputs under the chosen directory:

- `duck/duck.mp4`, `cat/cat.mp4`, `creature/creature.mp4`, and `bird.mp4` for Bird.
- Each case's `inputs/`: `object_labels.png`, `environment_labels.png`,
  `preview.gif`, `seed.png`, prepared source/label files, `scene.json`, and
  `scene_121.json`.
- Each case's `<case>_review/`: full-resolution seed, conditioning buffers,
  generation manifest, and prompt; `prepare.log` and `inference.log` sit beside it.

The default output directory has a timestamp. An explicit `--output-dir` reuses
that directory and can overwrite outputs for the selected cases. The script
stops on errors; use the same example script with `--generate-only` to retry it.

## Run the duck demo with SV3D_p

Complete the [SV3D setup](../../docs/SV3D_COMPOSITE.md#setup) on the GPU VM.
Run these commands from the repository root in `cosmos-predict1` with the
`SV3D_*` exports from setup. If you already have a prepared duck scene, set
`duck_output` to its original `--output-dir` and skip the preparation command.

```bash
duck_output=outputs/duck_sv3d_demo

python scripts/composite_examples/run_duck.py --prepare-only \
  --output-dir "$duck_output"

python -m scripts.composite_examples.sv3d \
  --scene-spec "$duck_output/duck/inputs/scene_121.json" \
  --output-dir "$duck_output/duck/sv3d" \
  --backface-culling --filter-points-threshold 0.05

python scripts/composite_examples/run_duck.py --generate-only \
  --sv3d-mask-dir "$duck_output/duck/sv3d" \
  --backface-culling --filter-points-threshold 0.05 \
  --output-dir "$duck_output"
```

Inspect `$duck_output/duck/sv3d/aligned/preview_object.gif` before generation.
The final video is `$duck_output/duck/duck.mp4`. Use the same camera path,
backface-culling setting, and depth threshold during alignment and generation.
Duck accepts `--sv3d-mask-dir` directly. For Cat, Creature, or Bird, use their
runner to prepare the scene and the [composite CLI to generate with SV3D masks](../../docs/SV3D_COMPOSITE.md#other-prepared-demo-scenes).

## Camera trajectory input

The **only** trajectory format is a JSON object with `version` and `poses`.
Each pose has `time` and a numeric 4×4 OpenCV world-to-camera matrix `w2c`.
For example, save this as `my_camera.json`:

```json
{
  "version": 1,
  "poses": [
    {
      "time": 0,
      "w2c": [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
      ]
    },
    {
      "time": 1,
      "w2c": [
        [1, 0, 0, -0.2],
        [0, 1, 0, 0],
        [0, 0, 1, -0.1],
        [0, 0, 0, 1]
      ]
    }
  ]
}
```

This moves the camera 0.2 world units right and 0.1 forward, keeping its
orientation unchanged. Run it with:

```bash
.venv/bin/python scripts/composite_examples/run_creature.py --prepare-only \
  --camera-path my_camera.json --output-dir outputs/creature_custom_camera
```

- `time` is a fraction of the shot: 0 is the start and 1 the end. Multiple poses
  must have strictly increasing times spanning both endpoints. A single pose at
  time 0 produces a stationary camera.
- `w2c` maps a world point into camera coordinates: `p_camera = R @ p_world + t`.
  Its upper-left 3×3 block is rotation; the last column contains translation.
  Camera axes are right, down, forward. For a camera center `C`, translation is
  `t = -R @ C`. The bottom row must be `[0,0,0,1]`.
- Distances are absolute cache world units, not necessarily meters. No units,
  object targets, scene-relative scaling or look-at behavior are inferred.
- Between poses, camera centers interpolate linearly and rotations use
  shortest-arc quaternion SLERP. Add intermediate poses to define curves,
  acceleration, pauses, or rotations longer than 180 degrees.
- Authored matrices are retained exactly (at float32 precision) at matching sample
  times. The bundled files have 121 numeric poses; editing or replacing them
  changes that demo's trajectory without adding Python functions.
- Intrinsics remain in the scene and scale for output resolution. These JSONs
  specify extrinsics only.
- The sampler permits any first pose. GEN3C generation still requires the first
  camera to match the environment seed camera; these demos start at identity.

Extra fields are rejected, including `target`, `position`, `orientation`,
`kind`, `preserve_initial`, and per-pose `easing`. Older movement-specification
JSONs must be replaced with numeric poses. Existing `scene.json` camera matrices
can still be consumed directly by the renderer and generation pipeline.
