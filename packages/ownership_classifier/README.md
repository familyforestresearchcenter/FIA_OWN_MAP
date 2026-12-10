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
6. matching, mask creation, and hard-match lookup live in `resources\keyword_resources.py`
7. cleaning resources live in `package_data\default_name_cleaning.json`

Package layout:

1. `ownership_classifier` keeps only ownership-classification logic
2. name matching lives in `packages\name_matching\`
3. shared utilities live in `packages\ownership_shared\`
4. classifier-specific helpers do not live in `core\helpers\`

Default keyword seed:

1. `package_data\default_keywords.json` is seeded from the legacy ownership pipeline sources
2. the seed pulls forward terms from the old `keywords.csv` banks plus additions that were embedded in `configs.py` and `Classify_Unknowns_opt.py`
3. explicit known corporate names from the legacy `ckw` list are marked with term-level `hard_match: true` and `OWNCD: 41`
4. many entries are still source-grouped and can be consolidated further over time
