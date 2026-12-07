# Contributing Checkpoints

JAxtar resolves official pretrained checkpoints through a declarative JSON catalog (`config/checkpoint_manifest.json`) and supports explicit `hf://` URIs for user-hosted models without maintainer approval.

## Saving Shareable Checkpoints

Training (`jaxtar distance-train`) automatically saves self-describing `.safetensors` checkpoints embedding `role`, `blueprint`, and `puzzle` (`PuzzleMetadata`) in the file header.

When saving programmatically via `NeuralDistanceBase.save_model(path, metadata=None)`:

- Always save canonical `float32` weights before calling `to_inference()`. Quantized (`aqt`) or `bfloat16` inference weights are rejected.
- Use a `.safetensors` path outside `HF_HUB_CACHE`.

## Sharing via `hf://`

1. Log in to Hugging Face Hub:

   ```bash
   hf auth login
   ```

2. Upload your `.safetensors` checkpoint to your own repository:

   ```bash
   hf upload <your-handle>/my-jaxtar-models runs/.../heuristic_final.safetensors rubikscube/heuristic.safetensors
   ```

3. Run search or evaluation directly with the pinned 40-character commit SHA:

   ```bash
   uv run jaxtar test astar -p rubikscube \
     --model hf://<your-handle>/my-jaxtar-models@<40-char-sha>/rubikscube/heuristic.safetensors
   ```

   Omitting `@<sha>` resolves the current default branch and logs a warning with the resolved 40-character `resolved_revision` for reproducibility.

## Registering Official Catalog Aliases

To add or update an official alias in `config/checkpoint_manifest.json`:

1. Upload the verified `.safetensors` file and record its 40-character hex commit `revision`.
2. Add the artifact entry under `artifacts` and map it under `catalog.<puzzle-key>.<role>.<alias>` in `config/checkpoint_manifest.json` (no `.pkl` entries).
3. Validate manifest and packaging contracts offline:

   ```bash
   python .github/scripts/check_runtime_contracts.py --root . --offline
   ```

## Cache Management

Remote checkpoints are cached read-only inside `HF_HUB_CACHE` (configured via `HF_HUB_CACHE` or `HF_HOME`), never inside the current working directory. Clean unused blobs with `hf cache scan` and `hf cache delete`.
