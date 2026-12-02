# Predicting missing object coverage for composite GEN3C

Status: implemented behind an opt-in CLI flag. Generation comparisons are pending.

## Ultimate goal

Generate coherent videos from object and environment images while allowing GEN3C
to complete missing object surfaces. Prevent environment conditioning from filling
regions where an object should appear, including cropped horns and sides exposed
by camera motion. Keep completion inside video diffusion, without retraining
GEN3C or generating a complete 3D asset first.

## Approach

For each target frame and selected object:

1. Render the object independently at its placed position using the target camera.
   Render the environment separately using the same camera.
2. Predict the object's full silhouette with a pretrained amodal segmentation
   model. Supply the incomplete render, its coverage, and the original object
   reference through a predictor adapter where supported. See
   [SDAmodal integration](SDAMODAL_INTEGRATION.md) for that model's setup and preprocessing.
3. Compute missing coverage: `missing = predicted_silhouette & ~object_coverage`.
   Ensure the predicted silhouette includes observed object coverage.
4. Resolve visibility between observed surfaces using the existing shared depth
   test, retaining separate source buffers.
5. Union missing coverage across objects. Clear environment RGB and coverage
   wherever that union overlaps rendered environment pixels.
6. Fuse the resulting source buffers through the existing compositing step and
   pass the resulting RGB and coverage to diffusion. GEN3C synthesizes the newly
   exposed unknown regions.

The predictor processes cache renders, not generated video frames. No separate
object video generation pass is required. Preserve environment geometry in the
cache; suppress only its contribution to the current frame's conditioning.

## Mask contract

| Mask | Meaning |
| --- | --- |
| Object coverage | Observed pixels rendered independently from the object cache |
| Predicted silhouette | Estimated complete object extent in the target view |
| Missing coverage | Predicted extent without observed object pixels |
| Conditioning coverage | `1` for valid rendered evidence; `0` for unknown pixels |

Suppressed environment pixels receive RGB `-1` and conditioning coverage `0`.
Never mark predicted missing pixels as valid object evidence. Retain source slot
ordering and the existing RGB `[1,T,N,3,H,W]` and coverage `[1,T,N,1,H,W]` shapes
until fusion reduces the source axis to one buffer for diffusion. The complete
image-space seed remains the input to the existing seed path.

Prediction is per object, identified by source and instance ID. Conditioning
buffers belong to sources and may contain multiple objects. Clear only pixels
owned by environment instance `0`, including when its source also supplies objects.

## Implementation changes

- `cache3d_composite.py`: expose independent per-object renders before joint
  visibility resolution. Current source buffers are produced after the shared
  depth test and cannot substitute for these inputs.
- New predictor module: accept object renders and references; return target-sized
  silhouettes. Keep model-specific preprocessing behind an adapter. Select a
  pretrained model by evaluating incomplete renders; ordinary segmentation does
  not infer absent surfaces. Reference conditioning depends on model support.
- `gen3c_composite_pipeline.py`: invoke prediction per chunk, apply missing masks
  to environment conditioning, and retain the existing diffusion interface.
- Review outputs: save observed coverage, predicted silhouettes, missing masks,
  and conditioning before and after suppression. Record predictor identity,
  settings, and suppressed pixel counts. Default the feature to disabled.

## Initial limits

The first version suppresses environment pixels without protecting foreground
obstacles; diffusion must infer those relationships from the seed and remaining
conditioning. Evaluate this explicitly. Depth-based protection is a later extension.
Target-view silhouette accuracy, cropped-input completion, and temporal stability
are unresolved predictor requirements. A source-view amodal mask alone is
insufficient for large camera changes.

## Validation

First use manually supplied silhouettes to isolate whether masking improves
GEN3C completion. Then evaluate a pretrained predictor on cropped horns, a side
orbit, and an environment foreground obstacle. Compare against identical runs
with the feature disabled for object completeness and temporal consistency.

Test mask subtraction and union, RGB/coverage clearing, unchanged observed object
buffers, stable source slots, disabled-path equivalence, and chunk boundaries.
