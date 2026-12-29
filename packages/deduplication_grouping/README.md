# deduplication_grouping

Deduplicates owner names and groups them into shared ownership IDs, per ownership class (`owncd`). Rows are
planned into class-specific blocks (family rows are additionally batched by contact address), seeded from known
entities and cleaned/metaphone name matches, and then numbered into ownership and household IDs.

## Public API

Import from `deduplication_grouping` (see `__init__.py` for the full `__all__`):

- `DeduplicationGroupingOrchestrator` - `run_columns(GroupingColumns, max_workers=, logger=)` is the only
  entry point. The row-based `run()`/`build_plan()` API was removed. `run_columns` raises `ValueError`
  (before any work or logging) if `source_id` values repeat, or if any `owncd` has no block plan (rows with
  `is_unavailable` are routed to the -99 block regardless of `owncd`). Results are positional.
- `DeduplicationGroupingHelper` - name cleaning, metaphone codes, and name-reduction plans
- `KnownEntityResources`, `NameExpanderResources` - JSON-backed reference data
- `default_deduplication_grouping_orchestrator`, `default_deduplication_grouping_helper`,
  `default_deduplication_grouping_logger` - default factories
- `DeduplicationGroupingLogDefinitions` - the package's log event definitions

## Layout

- `src\scripts\` - `orchestrator.py`
- `src\helpers\` - `matching.py`, `known_entity_resources.py`, `name_expander_resources.py`, `logging.py`
- `src\schemas\` - `models.py`
- `src\resources\` - JSON reference data
- `tests\` - unit tests

The package root `__init__.py` re-exports the public API.

## Logging

`logging.py` defines the package-owned events (`DEDUPLICATION_GROUPING_STARTED`, `_COMPLETED`,
`_PROGRESS_CAPTURED`, `_TIMING_CAPTURED`) and emits them with
`source_package="deduplication_grouping"`.

## Tests

Run from the `packages\` folder:

```
python -m pytest deduplication_grouping -q --no-header
```

Do not run pytest from inside the package folder: `src\helpers\logging.py` could shadow the stdlib `logging` module.
