from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4


DEBUG = "DEBUG"
WARN = "WARN"
ERROR = "ERROR"


def _new_run_id() -> str:
    return str(uuid4())


def _created_at_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty_events_by_level() -> dict[str, list[dict[str, Any]]]:
    return {DEBUG: [], WARN: [], ERROR: []}


def _empty_event_counts() -> dict[str, int]:
    return {DEBUG: 0, WARN: 0, ERROR: 0}


def _empty_issues() -> dict[str, list[dict[str, Any]]]:
    return {"record": [], "stage": [], "run": []}


class MetricNames:
    ROW_COUNT = "row_count"
    UNIQUE_ID_COUNT = "unique_id_count"
    DUPLICATE_ROW_COUNT = "duplicate_row_count"
    NULL_ID_COUNT = "null_id_count"
    DATA_SIZE_BYTES = "data_size_bytes"
    ELAPSED_SECONDS = "elapsed_seconds"
    ROWS_PER_SECOND = "rows_per_second"
    MISSING_ID_COUNT = "missing_id_count"
    EXTRA_ID_COUNT = "extra_id_count"
    FALLBACK_ROW_COUNT = "fallback_row_count"
    UNRESOLVED_ROW_COUNT = "unresolved_row_count"
    FLAGGED_ROW_COUNT = "flagged_row_count"
    OVERLAP_ROW_COUNT = "overlap_row_count"
    OVERLAY_FEATURE_COUNT = "overlay_feature_count"
    MATCHED_ROW_COUNT = "matched_row_count"
    OWNERSHIP_ID_COUNT = "ownership_id_count"
    CLASS_DISTRIBUTION = "class_distribution"
    WORKER_COUNT = "worker_count"
    CHUNK_SIZE = "chunk_size"
    USED_PARALLELISM = "used_parallelism"
    BLOCK_COUNT = "block_count"
    FAMILY_BATCH_COUNT = "family_batch_count"
    UNLABELED_ROW_COUNT = "unlabeled_row_count"
    TRACE_EVENT_COUNT = "trace_event_count"
    VALIDATION_WARNING_COUNT = "validation_warning_count"


@dataclass(frozen=True, slots=True)
class LogDefinition:
    code: str
    level: str
    event_type: str
    note: str


@dataclass(frozen=True, slots=True)
class IssueDefinition:
    issue_code: str
    issue_text: str
    severity: str = ERROR
    resolution: str | None = None
    is_fixed: bool = False
    notes: str | None = None


@dataclass(frozen=True, slots=True)
class IssueRegistry:
    issues: dict[str, IssueDefinition] = field(default_factory=dict)
    source_path: Path | None = None

    @classmethod
    def empty(cls) -> "IssueRegistry":
        return cls()

    @classmethod
    def from_csv(cls, path: str | Path) -> "IssueRegistry":
        source_path = Path(path)
        if not source_path.exists():
            raise FileNotFoundError(f"Issue registry does not exist: {source_path}")

        issues: dict[str, IssueDefinition] = {}
        with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"Issue registry is missing a header row: {source_path}")
            for line_number, row in enumerate(reader, start=2):
                issue_code = str(row.get("issue_code") or "").strip()
                if not issue_code:
                    raise ValueError(
                        f"Issue registry row {line_number} is missing issue_code: {source_path}"
                    )
                if issue_code in issues:
                    raise ValueError(
                        f"Issue registry contains duplicate issue_code {issue_code!r}: {source_path}"
                    )
                issues[issue_code] = IssueDefinition(
                    issue_code=issue_code,
                    issue_text=str(row.get("issue_text") or issue_code).strip(),
                    severity=_normalize_level(str(row.get("severity") or ERROR)),
                    resolution=str(row.get("resolution") or "").strip() or None,
                    is_fixed=_parse_bool(row.get("is_fixed")),
                    notes=str(row.get("notes") or "").strip() or None,
                )
        return cls(issues=issues, source_path=source_path)

    def lookup(self, issue_code: str) -> IssueDefinition | None:
        return self.issues.get(issue_code)


@dataclass(frozen=True, slots=True)
class LoggingSettings:
    json_path: Path | None = None
    debug_enabled: bool = False
    console_output: bool = True
    persist_every_n_records: int = 1
    issue_registry_path: Path | None = None
    fail_on_unknown_issue_code: bool = False


@dataclass(slots=True)
class StructuredLogger:
    settings: LoggingSettings = field(default_factory=LoggingSettings)
    run_id: str = field(default_factory=_new_run_id)
    state_or_region: str | None = None
    created_at_utc: str = field(default_factory=_created_at_utc)
    events: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    events_by_level: dict[str, list[dict[str, Any]]] = field(default_factory=_empty_events_by_level)
    event_count_by_level: dict[str, int] = field(default_factory=_empty_event_counts)
    metric_count_by_stage: dict[str, int] = field(default_factory=dict)
    issues: dict[str, list[dict[str, Any]]] = field(default_factory=_empty_issues)
    issue_registry: IssueRegistry = field(init=False)
    _pending_persist_count: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self.issue_registry = (
            IssueRegistry.from_csv(self.settings.issue_registry_path)
            if self.settings.issue_registry_path is not None
            else IssueRegistry.empty()
        )

    def emit(
        self,
        definition: LogDefinition,
        *,
        stage_name: str,
        scope: str = "stage",
        state_or_region: str | None = None,
        prcldmpid: str | None = None,
        record_id: str | None = None,
        source_package: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        normalized_scope = _normalize_scope(scope)
        issue = self.issue_registry.lookup(definition.code) if definition.event_type == "issue" else None
        if (
            definition.event_type == "issue"
            and issue is None
            and self.settings.fail_on_unknown_issue_code
        ):
            raise KeyError(f"Unknown issue code: {definition.code}")
        level = issue.severity if issue is not None else _normalize_level(definition.level)
        if level == DEBUG and not self.settings.debug_enabled:
            return
        event = {
            "timestamp_utc": _utc_now(),
            "run_id": self.run_id,
            "stage_name": stage_name,
            "level": level,
            "event_type": definition.event_type,
            "scope": normalized_scope,
            "state_or_region": state_or_region or self.state_or_region,
            "record_id": record_id or prcldmpid,
            "PRCLDMPID": prcldmpid,
            "source_package": source_package,
            "issue_code": definition.code,
            "issue_text": issue.issue_text if issue is not None else definition.note,
            "issue_resolution": issue.resolution if issue is not None else None,
            "issue_is_fixed": issue.is_fixed if issue is not None else None,
            "issue_notes": issue.notes if issue is not None else None,
            "message": issue.issue_text if issue is not None else definition.note,
            "details": _json_safe(details or {}),
        }
        self.events.append(event)
        self.events_by_level.setdefault(level, []).append(event)
        self.event_count_by_level[level] = self.event_count_by_level.get(level, 0) + 1
        if definition.event_type == "issue":
            self.issues[normalized_scope].append(event)
        self._console(event)
        self._mark_dirty()

    def metric(
        self,
        stage_name: str,
        name: str,
        value: Any,
        *,
        unit: str | None = None,
        source_package: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        record = {
            "timestamp_utc": _utc_now(),
            "run_id": self.run_id,
            "stage_name": stage_name,
            "source_package": source_package,
            "name": name,
            "value": _json_safe(value),
            "unit": unit,
            "details": _json_safe(details or {}),
        }
        self.metrics.setdefault(stage_name, []).append(record)
        self.metric_count_by_stage[stage_name] = self.metric_count_by_stage.get(stage_name, 0) + 1
        self._mark_dirty()

    def ingest(self, other: "StructuredLogger") -> None:
        for event in other.events:
            merged_event = dict(event)
            merged_event["run_id"] = self.run_id
            merged_event["state_or_region"] = merged_event.get("state_or_region") or self.state_or_region
            self.events.append(merged_event)
            level = merged_event["level"]
            self.events_by_level.setdefault(level, []).append(merged_event)
            self.event_count_by_level[level] = self.event_count_by_level.get(level, 0) + 1
        for stage_name, records in other.metrics.items():
            normalized_records = []
            for record in records:
                merged_record = dict(record)
                merged_record["run_id"] = self.run_id
                normalized_records.append(merged_record)
            self.metrics.setdefault(stage_name, []).extend(normalized_records)
            self.metric_count_by_stage[stage_name] = self.metric_count_by_stage.get(stage_name, 0) + len(
                normalized_records
            )
        for scope, records in other.issues.items():
            normalized_issues = []
            for record in records:
                merged_record = dict(record)
                merged_record["run_id"] = self.run_id
                merged_record["state_or_region"] = merged_record.get("state_or_region") or self.state_or_region
                normalized_issues.append(merged_record)
            self.issues.setdefault(scope, []).extend(normalized_issues)
        self._mark_dirty()

    def as_dict(self) -> dict[str, Any]:
        summary = {
            "event_count_by_level": dict(self.event_count_by_level),
            "issue_count_by_scope": {scope: len(events) for scope, events in self.issues.items()},
            "metric_count_by_stage": dict(self.metric_count_by_stage),
        }
        return {
            "run": {
                "run_id": self.run_id,
                "state_or_region": self.state_or_region,
                "created_at_utc": self.created_at_utc,
                "json_path": _display_path(self.settings.json_path) if self.settings.json_path is not None else None,
                "debug_enabled": self.settings.debug_enabled,
            },
            "summary": summary,
            "events": dict(self.events_by_level),
            "issues": self.issues,
            "metrics": self.metrics,
        }

    def _console(self, event: dict[str, Any]) -> None:
        if not self.settings.console_output or event["level"] not in {WARN, ERROR}:
            return
        print(f'[{event["level"]}] [{event["stage_name"]}] {event["issue_code"]}: {event["message"]}')

    def flush(self) -> None:
        self._persist(force=True)

    def _mark_dirty(self) -> None:
        self._pending_persist_count += 1
        if self._pending_persist_count >= max(1, self.settings.persist_every_n_records):
            self._persist()

    def _persist(self, *, force: bool = False) -> None:
        if self.settings.json_path is None:
            return
        if not force and self._pending_persist_count == 0:
            return
        self.settings.json_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings.json_path.write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")
        self._pending_persist_count = 0


def default_structured_logger(
    *,
    log_name: str,
    base_dir: str | Path | None = None,
    debug: bool | None = None,
    debug_enabled: bool = False,
    console_output: bool = True,
    persist_every_n_records: int = 25,
    issue_registry_path: str | Path | None = None,
    fail_on_unknown_issue_code: bool = False,
) -> StructuredLogger:
    root = Path(base_dir) if base_dir is not None else Path.cwd()
    json_path = root / "logs" / f"{log_name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    resolved_debug_enabled = debug if debug is not None else debug_enabled
    return StructuredLogger(
        settings=LoggingSettings(
            json_path=json_path,
            debug_enabled=resolved_debug_enabled,
            console_output=console_output,
            persist_every_n_records=persist_every_n_records,
            issue_registry_path=Path(issue_registry_path) if issue_registry_path is not None else None,
            fail_on_unknown_issue_code=fail_on_unknown_issue_code,
        )
    )


def _display_path(path: Path) -> str:
    cwd = Path.cwd()
    if path.drive and cwd.drive and path.drive.lower() != cwd.drive.lower():
        return str(path)
    return os.path.relpath(path, cwd)


def dataframe_metrics(frame, *, id_col: str | None = None) -> dict[str, Any]:
    metrics = {
        MetricNames.ROW_COUNT: int(len(frame)),
        MetricNames.DATA_SIZE_BYTES: int(frame.memory_usage(index=True, deep=True).sum()),
    }
    if id_col is None or id_col not in frame.columns:
        return metrics
    ids = frame[id_col]
    unique_id_count = int(ids.nunique(dropna=True))
    metrics[MetricNames.UNIQUE_ID_COUNT] = unique_id_count
    metrics[MetricNames.NULL_ID_COUNT] = int(ids.isna().sum())
    metrics[MetricNames.DUPLICATE_ROW_COUNT] = int(len(frame) - unique_id_count)
    return metrics


def coverage_metrics(before_ids: set[str], after_ids: set[str]) -> dict[str, int]:
    return {
        MetricNames.MISSING_ID_COUNT: int(len(before_ids - after_ids)),
        MetricNames.EXTRA_ID_COUNT: int(len(after_ids - before_ids)),
    }


def processing_rate(row_count: int, elapsed_seconds: float) -> float | None:
    if elapsed_seconds <= 0:
        return None
    return row_count / elapsed_seconds


def timing_details(
    *,
    elapsed_seconds: float,
    row_count: int | None = None,
    extra_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    details: dict[str, Any] = {
        MetricNames.ELAPSED_SECONDS: elapsed_seconds,
    }
    if row_count is not None:
        details[MetricNames.ROW_COUNT] = row_count
        rows_per_second = processing_rate(row_count, elapsed_seconds)
        if rows_per_second is not None:
            details[MetricNames.ROWS_PER_SECOND] = rows_per_second
    if extra_details:
        details.update(extra_details)
    return details


STAGE_STARTED = LogDefinition("STAGE_STARTED", DEBUG, "stage_start", "Stage execution started.")
STAGE_COMPLETED = LogDefinition("STAGE_COMPLETED", DEBUG, "stage_complete", "Stage execution completed.")
STEP_TIMING_CAPTURED = LogDefinition("STEP_TIMING_CAPTURED", DEBUG, "timing", "Step processing time captured.")
PARCEL_COVERAGE_CHANGED = LogDefinition(
    "PARCEL_COVERAGE_CHANGED", ERROR, "issue", "Parcel coverage changed during a parcel-preserving step.",
)


def id_set(table, id_col: str) -> set[str]:
    return set(table[id_col].dropna().astype(str))


def assert_parcel_coverage(
    logger: StructuredLogger,
    stage_name: str,
    before_ids: set[str],
    after_table,
    id_col: str,
    *,
    source_package: str,
) -> None:
    """Log coverage metrics and raise if a parcel-preserving step added or dropped ids."""
    after_ids = id_set(after_table, id_col)
    metrics = coverage_metrics(before_ids, after_ids)
    for name, value in metrics.items():
        logger.metric(stage_name, name, value, source_package=source_package, details={"id_col": id_col})
    if metrics[MetricNames.MISSING_ID_COUNT] > 0 or metrics[MetricNames.EXTRA_ID_COUNT] > 0:
        logger.emit(
            PARCEL_COVERAGE_CHANGED,
            stage_name=stage_name,
            source_package=source_package,
            details={
                **metrics,
                "id_col": id_col,
                "sample_missing_ids": sorted(before_ids - after_ids)[:25],
                "sample_extra_ids": sorted(after_ids - before_ids)[:25],
            },
        )
        raise RuntimeError(
            f"{stage_name} changed coverage for {id_col}: "
            f"missing={metrics[MetricNames.MISSING_ID_COUNT]} extra={metrics[MetricNames.EXTRA_ID_COUNT]}"
        )


def log_step_timing(
    logger: StructuredLogger,
    *,
    source_package: str,
    stage_name: str,
    step_name: str,
    elapsed_seconds: float,
    row_count: int | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    step_details = {"step_name": step_name, **(details or {})}
    timing_payload = timing_details(
        elapsed_seconds=elapsed_seconds, row_count=row_count, extra_details=step_details,
    )
    logger.metric(
        stage_name, MetricNames.ELAPSED_SECONDS, elapsed_seconds,
        unit="seconds", source_package=source_package, details=step_details,
    )
    rows_per_second = timing_payload.get(MetricNames.ROWS_PER_SECOND)
    if rows_per_second is not None:
        logger.metric(
            stage_name, MetricNames.ROWS_PER_SECOND, rows_per_second,
            unit="rows_per_second", source_package=source_package, details=step_details,
        )
    logger.emit(
        STEP_TIMING_CAPTURED, stage_name=stage_name, source_package=source_package, details=timing_payload,
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _normalize_level(value: str) -> str:
    normalized = value.strip().upper()
    aliases = {"INFO": DEBUG, "WARNING": WARN}
    normalized = aliases.get(normalized, normalized)
    if normalized not in {DEBUG, WARN, ERROR}:
        raise ValueError(f"Unsupported log level: {value}")
    return normalized


def _parse_bool(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def _normalize_scope(value: str) -> str:
    normalized = value.strip().lower()
    if normalized not in {"record", "stage", "run"}:
        raise ValueError(f"Unsupported log scope: {value}")
    return normalized


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:  # noqa: BLE001
            return str(value)
    return value
