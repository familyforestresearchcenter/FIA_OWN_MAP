# ownership-classifier

Ownership classification package used by the refactored pipeline.

This package lives inside `pipeline_rearchitecture` but is installed and tested as its own package.

Key paths:

1. `src\ownership_classifier\` - source
2. `tests\` - unit, silver, and golden tests
3. `pyproject.toml` - package metadata and entrypoints

Keyword resources:

1. keyword resources are authored as a JSON dictionary keyed by canonical name
2. canonical entries carry:
   - `keyword_group`
   - `OWNCD`
   - `unique_owner`
   - `search_terms`
3. each `search_terms` entry is keyed by the raw term and carries:
   - `acronym`
   - `hard_match`
4. `CanonicalKeyword` is the main model
5. `Keyword` and `KeywordGroup` stay small
6. matching, mask creation, and hard-match lookup live in `keywords\keyword_resources.py`
7. cleaning resources live in `package_data\default_name_cleaning.json`

Package layout (`src\ownership_classifier\`):

1. `schemas\` holds the input, result, and feature contracts
2. `keywords\` holds keyword models, keyword resources, and search results
3. `text_cleaning\` holds normalization and regex cleaning with their resources
4. `features\` holds structure signals, state references, keyword resolution, and the feature builder
5. `model\` holds model assets, linear inference, and reconciliation
6. `orchestration\` holds the pipeline adapter, the process-pool runner (`parallel.py`), and trace recording
7. `training\` is a stand-alone subpackage that depends only on `features`, `keywords`, and `text_cleaning`
8. dependencies flow one way: `schemas` ← `keywords` ← `text_cleaning` ← `features` ← `orchestration`, with `model` depending only on `schemas`
9. name matching lives in `packages\name_matching\` and shared utilities in `packages\ownership_shared\`

Default keyword seed:

1. `package_data\default_keywords.json` is seeded from the legacy ownership pipeline sources
2. the seed pulls forward terms from the old `keywords.csv` banks plus additions that were embedded in `configs.py` and `Classify_Unknowns_opt.py`
3. explicit known corporate names from the legacy `ckw` list are marked with term-level `hard_match: true` and `OWNCD: 41`
4. many entries are still source-grouped and can be consolidated further over time
