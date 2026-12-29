# classifier

Ownership classification package used by the refactored pipeline.

This package lives inside `pipeline_rearchitecture` and is importable as `classifier` from the `packages\` root.

Key paths:

1. `src\` - source (`classifier.src`)
2. `tests\` - unit, silver, and golden tests
3. `pyproject.toml` - package metadata and the `classifier` console script (`classifier.src.scripts.cli:main`)

Run tests from `packages\`: `python -m pytest classifier -q --no-header`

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
6. matching, mask creation, and hard-match lookup live in `src\helpers\keywords\keyword_resources.py`
7. cleaning resources live in `src\resources\default_name_cleaning.json`

Package layout (`src\`):

1. `scripts\` holds the entry points: `cli.py`, `classifier.py` (the pipeline adapter and its worker functions), and `parallel.py` (a generic process-pool runner)
2. `schemas\` holds the input, result, feature, and keyword dataclass contracts (`io.py`, `results.py`, `keyword*.py`, `canonical_keyword.py`)
3. `helpers\` holds topic folders:
   - `keywords\` - search results and keyword resources (`keyword_loader.py` parses JSON, `keyword_matcher.py` compiles and runs regex matchers); keyword models are re-exported from `schemas`
   - `text_cleaning\` - normalization and regex cleaning with their resources
   - `features\` - the feature builder, keyword resolution (`keyword_resolution.py` coordinates; `agency_hints.py` holds the named-agency and name-fragment rules), state references, and structure signals (`structure_patterns.py` shared regexes, `structure_signals.py` runtime scalar path, `structure_batch.py` vectorized training path)
   - `model\` - model assets, linear inference, and reconciliation
   - `hard_gate.py` - the hard gate that locks a class before model scoring
   - `logging.py` - structured logging definitions
4. `resources\` holds the default keyword, name-cleaning, abbreviation, state-reference, and model-bundle files
5. `training\` is a stand-alone subpackage (sibling of `helpers`) that depends only on `helpers.features`, `helpers.keywords`, and `helpers.text_cleaning`
6. dependencies flow one way: `schemas` ← `helpers` ← `scripts`
7. deduplication and grouping lives in `packages\deduplication_grouping\` and shared utilities in `packages\shared\`

Default keyword seed:

1. `src\resources\default_keywords.json` is seeded from the legacy ownership pipeline sources
2. the seed pulls forward terms from the old `keywords.csv` banks plus additions that were embedded in `configs.py` and `Classify_Unknowns_opt.py`
3. explicit known corporate names from the legacy `ckw` list are marked with term-level `hard_match: true` and `OWNCD: 41`
4. many entries are still source-grouped and can be consolidated further over time
