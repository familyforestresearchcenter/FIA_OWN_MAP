# Roadmap

Carried over from the former `pipeline_todo.py`. Items marked "confirm" look partly or fully done in the repo and need a status check.

## Data acquisition

- Automate reference-layer downloads (NLCD, TCC, PAD, Indigenous lands), including NLCD and TCC confidence layers; document source URLs, versions and staging paths.
- Locate published confusion matrices for NLCD and TCC with enough provenance to support error propagation.

## Error analysis

- Integrate landcover uncertainty: decide where uncertainty metrics are computed and stored.
- Add per-class state sampling outputs suitable for review and QA.
- Scope an error-analysis method for the collapsed national layer.
- Estimate accuracy for interpolated pixels: mask known pixels as unknown, interpolate, cross-validate against true labels, and report a global value and a per-code value.
- Interpolated unknown-area national layer, kept separate from the unknown-aware output (confirm: `run_interpolate_unknown_forest.py` and the interpolation report exist).

## Documentation and presentation

- Refresh package and project READMEs for the raster, uncertainty and download work (confirm).
- Write an end-to-end pipeline README listing every input dataset and where it enters the workflow.
- Create a symbology-group reference with hex colors.
- Sum pixels by ownership class once 2025 completes (in progress: `run_state_class_counts.py` is WIP).
- Add a technical-report step after national stitching: ingest state and stitch logs; cover warnings and errors, per-state estimates, final layer metrics, and runtimes per state and cumulative, with graphs.

## Classifier

- Wire `ClassificationKeywordResources.validate()` and `validate_required_groups()` into resource loading, so a keyword JSON that lacks groups the keyword search expects (`corporate`, `corporate_known`) fails at startup instead of silently dropping `kw_<group>` features.
- Call `ClassificationModelAssets.validate_exists()` when the model bundle loads, so a bad bundle reports why it cannot score instead of silently returning no model result (`can_score()` returns only a bool).
