# SDAmodal integration

Status: implemented behind an opt-in CLI flag. Released-weight GPU validation is pending.

Implement SDAmodal as the predictor in the
[occlusion prediction design](COMPOSITE_OCCLUSION_PREDICTION_DESIGN.md).
That document defines rendering, mask operations, environment clearing, pipeline
integration, review outputs, and shared validation.

## Dependencies

- Use the [released SDAmodal network and checkpoint](https://github.com/Championchess/Amodal-Completion-in-the-Wild#model).
- Resolve dependency differences before loading both models together. Upstream
  pins Pillow 6.1; this project uses 11.1.0. Its DIFT code also uses older
  Diffusers interfaces.

## Predictor implementation

Add `sdamodal_predictor.py` with this interface:

- Input: target-view object RGB and observed coverage.
- Output: a boolean silhouette at the target resolution.

Load DIFT and SDAmodal once. Reuse the original repository's feature extraction,
preprocessing, inference, and mask restoration code. Adapt its file-based feature
loading and fixed CUDA placement to accept in-memory renders on the selected device.

Return an empty mask for empty coverage. Keep prediction randomness separate from
GEN3C and reuse masks for shared chunk-boundary frames. Release temporary tensors
before video generation; measure whether model offloading is needed. Record the
checkpoint, model settings, and random seed in the existing review manifest.

## Validation and limits

Check that the adapter preserves target coordinates, handles empty inputs, loads
the checkpoint correctly, and returns repeatable masks. Run the shared validation
cases on cache renders. Measure runtime and peak GPU memory.

SDAmodal is evaluated upstream on photographs, not incomplete cache renders.
Accurate completion of cropped parts and newly exposed sides is unverified.

## Running the adapter

Add `--sdamodal_checkpoint /path/to/ckpt_SDAmodal.tar` to the normal
`gen3c_composite` command. Use the released SDAmodal checkpoint linked above.
DIFT defaults to `stabilityai/stable-diffusion-2-1`. Pass
`--sdamodal_dift_model /path/to/local/diffusers-model` to load a local copy.
Set `--sdamodal_seed` to reproduce the predictor's noise independently of GEN3C.

The Python entry point accepts any `occlusion_predictor` with a
`predict(rgb, observed_coverage)` method that returns a boolean tensor.
The review directory contains the original `render_*.npz`, the post-suppression
`occlusion_*.npz`, and per-object mask files in `occlusion_objects_*/`.
Each `occlusion_objects_*/` directory also contains a looping
`preview_<source_hash>_<instance_id>.gif` for each object in that chunk.
Cyan shows observed coverage and amber shows predicted missing pixels.
The manifest records the checkpoint hash, DIFT settings, and per-frame counts.
