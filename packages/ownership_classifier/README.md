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
2. `keywords\` holds keyword models, search results, and keyword resources (`keyword_loader.py` parses JSON, `keyword_validation.py` checks definitions, `keyword_matcher.py` compiles and runs regex matchers)
3. `text_cleaning\` holds normalization and regex cleaning with their resources
4. `features\` holds the feature builder, keyword resolution (`keyword_resolution.py` coordinates; `agency_hints.py` holds the named-agency and name-fragment rules), state references, and structure signals (`structure_patterns.py` shared regexes, `structure_signals.py` runtime scalar path, `structure_batch.py` vectorized training path)
5. `model\` holds model assets, linear inference, and reconciliation
6. `gating\` holds the hard gate that locks a class before model scoring
7. `orchestration\` holds the pipeline adapter and its worker functions; `parallel.py` is a generic process-pool runner
8. `training\` is a stand-alone subpackage that depends only on `features`, `keywords`, and `text_cleaning`
9. dependencies flow one way: `schemas` ← `keywords` ← `text_cleaning` ← `features`, with `gating` on `keywords`, `model` on `schemas`, and `orchestration` on all of them
10. deduplication and grouping lives in `packages\deduplication_grouping\` and shared utilities in `packages\ownership_shared\`

Default keyword seed:

1. `package_data\default_keywords.json` is seeded from the legacy ownership pipeline sources
2. the seed pulls forward terms from the old `keywords.csv` banks plus additions that were embedded in `configs.py` and `Classify_Unknowns_opt.py`
3. explicit known corporate names from the legacy `ckw` list are marked with term-level `hard_match: true` and `OWNCD: 41`
4. many entries are still source-grouped and can be consolidated further over time
