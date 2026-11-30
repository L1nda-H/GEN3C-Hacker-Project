# Three composite GEN3C examples

Activate the configured GPU environment from
[GCP_COMPOSITE_INFERENCE.md](../../docs/GCP_COMPOSITE_INFERENCE.md), then run:

```bash
conda activate cosmos-predict1
python scripts/composite_examples/run_duck.py --output-dir outputs/duck_example
SEED_OCCLUSION_POLICY=allow python scripts/composite_examples/run_cat.py --output-dir outputs/cat_example
python scripts/composite_examples/run_creature.py --output-dir outputs/creature_example
```

Each script owns its example's preparation and generation pipeline. They accept
`--prepare-only`, `--generate-only`, and `--output-dir`. For example:

```bash
.venv/bin/python scripts/composite_examples/run_duck.py \
  --prepare-only --output-dir outputs/duck_example
```

Each Python script runs SAM segmentation, labeled source/cache persistence,
placement, 24-frame CPU previews, conversion to a 121-camera trajectory at
704 × 1280, and GEN3C diffusion for its example. They use the existing
[MVP driver](../evaluate_real_cache_mvp.py) and follow
[REAL_CACHE_MVP_EVALUATION.md](../../docs/REAL_CACHE_MVP_EVALUATION.md) and the
GCP guide. They expect dependencies, example batches, SAM tiny weights, and GEN3C
checkpoints to be installed already. Each uses all four offload flags and disables
guardrails, matching the GCP guide's inference command. Downloads and environment
installation remain the setup steps in those guides.

| Case | Composition | Placement in 320 × 240 preview |
| --- | --- | --- |
| `duck` | Duck body from `batch_0000` in `batch_0001` | Feet excluded; body height 120 pixels (half the image); lowest body pixels anchored to the measured water surface at (160, 204), with no foreground depth offset |
| `cat` | Cat from `batch_0002` in `batch_0007`, plus candle from `batch_0008` | Smaller cat on tabletop at man's anatomical right / image-left; base (115, 216), height 100; depth multiplier 0.95 puts it in front of the man and behind the monitor; handheld camera replaced with the lit candle and wax puddle |
| `creature` | Creature from `batch_0008` in the bed of `batch_0002` | Select creature rather than candle; base (113, 178), height 145; segment and exclude the original cat |

The half-height duck scales to approximately 352 pixels in the output. Imported
objects retain their source RGB-D depth, including observed surface relief.
These are static source caches with a forward and sideways dolly toward the
scene center; source motion is not replayed. Prepare existing scenes again if
their cached geometry was previously flattened to a plane. The cat demo also
projects the replacement candle using its source RGB-D and shared depth visibility
before baking it into the environment cache.
SAM determines the silhouette, and depth
determines occlusion. Check the previews for feet, ears, and monitor overlap.
Removing the bed cat leaves uncovered geometry. The seed builder now fills its
RGB background with CPU LaMa; source caches keep that geometry unknown. Set up
the TorchScript checkpoint using [LaMa setup](../../docs/LAMA_SEED_SETUP.md),
with no new packages. The camera-removal cat preparation saves a source-grid
`seed_removal_mask.png` for holes whose original IDs were discarded; rerun
preparation if an older result lacks this mask. Generation forwards it automatically.
Set `SEED_OCCLUSION_POLICY=allow` only after reviewing the seed uncertainty mask
when the inserted object overlaps synthesized background. The example runners
pass this setting to generation; the default remains `reject`.

The duck is segmented as a yellow body without its red feet. Positive clicks
select the body/head; negative clicks exclude the feet. A source-grid mask
refinement excludes rows 178 and below and red transition pixels from row 170,
retaining the beak. This avoids the depth discontinuity between body and feet.
The upright body uses its own bottom pixels as the pivot, placed at the water's
measured 3D position at (160, 204). The earlier 50-degree tilt is removed.
The prompt requests a floating belly and water-contact ripples; those appearance
effects are synthesized by GEN3C.

The cat example also segments out the camera between the man's hands and
inserts the candle from `batch_0008`, including its flame and melted wax puddle.
The candle is placed at base (162, 223), height 60 preview pixels, with its lowest
selected wax pixels anchored to a plane fitted to the visible tabletop below
the removed camera. This smaller, lower placement moves it slightly toward the
man in depth. Retained foreground geometry, including hands,
occludes it according to depth. Uncovered camera pixels remain holes for GEN3C
to complete. Segmentation and natural finger contact require visual review.

To fit GEN3C's two conditioning slots, candle RGB and planar depth are projected
into a new environment RGB-D source before cache construction; the cat uses
the other buffer. Original environment/camera labels and original candle source
and labels remain saved in `inputs/`. Inspect `candle_original_labels.png`,
`environment_labels.png` (camera removal), `environment_with_candle.png`, and
`camera_replacement.json`, along with the usual composite previews. This step
runs directly inside `run_cat.py`; no separate replacement script is needed.
The boxes are defined near the top of that script and can also be overridden:

```bash
CANDLE_BOX='163 94 240 218' CAMERA_REMOVE_BOX='139 164 186 226' \
  python scripts/composite_examples/run_cat.py
```

`CANDLE_BOX` refers to `batch_0008`; `CAMERA_REMOVE_BOX` refers to `batch_0007`.
Both use XYXY coordinates in the 320 × 240 source previews. Positive candle
points inside `run_cat.py` help SAM include the flame and wide wax base.

Each demo reads its own numeric camera trajectory:
[`creature.json`](trajectories/creature.json), [`duck.json`](trajectories/duck.json),
or [`cat.json`](trajectories/cat.json). These contain fixed absolute poses for
each demo. Camera movement is independent of scene geometry;
changing placement does not retarget or rescale the trajectory.

The duck path gradually lowers the camera by 2.5 cache world units and adjusts
its aim to keep the duck in frame, providing a lower view of the waterline. It retains
the original first camera. This movement is stored directly as numeric poses.

The creature path arcs 65° to the left around the fixed world-space pivot
(-0.20, 0.0, 1.35), exposing the missing backside of its cache while keeping
the creature in frame. It preserves the original first camera and eases into
and out of the orbit. This movement is also stored directly as numeric poses.

Pass a different poses-only file with `--camera-path my_camera.json`. Preparation
saves that JSON as `inputs/camera_path.json` and samples it for both the 24-frame
preview and 121-frame generation scene. `--generate-only` uses saved scene matrices;
adding `--camera-path` writes an override scene for that generation.
`CAMERA_DOLLY_FORWARD` and `CAMERA_DOLLY_SIDEWAYS` are no longer read.

For CPU preparation and later GPU generation in the same output directory:

```bash
.venv/bin/python scripts/composite_examples/run_duck.py \
  --prepare-only --output-dir outputs/duck_example

# On the GPU machine, in the configured GEN3C environment:
python scripts/composite_examples/run_duck.py \
  --generate-only --output-dir outputs/duck_example
```

Scene JSON stores absolute source artifact paths. If moving prepared outputs to
another machine, keep the same absolute paths or update `prepared_path` and
`labels_path` in `inputs/scene_121.json` for each case.

Use the corresponding script to run each composition. `camera_path.py` shares
only the dolly calculation; each Python script contains its own boxes, placement,
preparation, trajectory conversion, prompt, and diffusion invocation.
Run each script with your chosen Python executable; `CHECKPOINT_DIR` chooses the diffusion
checkpoint root (SAM stays at `checkpoints/sam2.1_hiera_tiny.pt`, as in the MVP).
`CAT_DEPTH_MULTIPLIER` adjusts monitor occlusion while preserving initial size
and position. `REMOVE_BED_CAT=0` keeps the original cat if desired. Set these
placement controls during preparation. `SEED`, `NUM_STEPS`, and `GUIDANCE`
configure diffusion (defaults: 1, 35, 1). Adjust segmentation boxes/base/height in
the script's `prepare()` function and prepare again for other placements.

Outputs under the chosen directory:

- `duck/duck.mp4`, `cat/cat.mp4`, `creature/creature.mp4`.
- Each case's `inputs/`: `object_labels.png`, `environment_labels.png`,
  `preview.gif`, `seed.png`, prepared source/label files, `scene.json`, and
  `scene_121.json`.
- Each case's `<case>_review/`: full-resolution seed, conditioning buffers,
  generation manifest, and prompt; `prepare.log` and `inference.log` sit beside it.

The default output directory has a timestamp. An explicit `--output-dir` reuses
that directory and can overwrite outputs for the selected cases. The script
stops on errors; use the same example script with `--generate-only` to retry it.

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
