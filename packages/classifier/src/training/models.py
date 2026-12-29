from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from ..helpers.features.keyword_resolution import resolve_keyword_search
from ..helpers.features.state_reference_resources import StateReferenceResources
from ..helpers.features.structure_batch import build_structure_frame
from ..helpers.keywords.keyword_resources import (
    ClassificationKeywordResources,
)
from ..helpers.text_cleaning.ownership_cleaning import OwnershipRegexCleaner, default_ownership_regex_cleaner


@dataclass(frozen=True, slots=True)
class TrainingMatrixConfig:
    corpus_path: Path
    label_column: str = "target_label"
    excluded_labels: tuple[str, ...] = ()
    test_size: float = 0.2
    random_state: int = 42
    output_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class TrainingMatrixArtifacts:
    feature_columns: tuple[str, ...]
    train_features: object
    test_features: object
    train_labels: object
    test_labels: object
    train_metadata: object
    test_metadata: object


def build_training_matrix_artifacts(
    config: TrainingMatrixConfig,
    *,
    cleaner: OwnershipRegexCleaner | None = None,
    keyword_resources: ClassificationKeywordResources | None = None,
    state_reference_resources: StateReferenceResources | None = None,
) -> TrainingMatrixArtifacts:
    import pandas as pd
    from sklearn.model_selection import train_test_split

    cleaner = cleaner or default_ownership_regex_cleaner()
    keyword_resources = keyword_resources or ClassificationKeywordResources.from_default_json()
    state_reference_resources = state_reference_resources or StateReferenceResources.from_default_json()

    corpus = pd.read_csv(config.corpus_path)
    _validate_training_corpus(corpus, config.label_column)

    labels = corpus[config.label_column].map(_normalize_label).rename(config.label_column)
    rows = corpus.copy()
    rows[config.label_column] = labels
    rows = _filter_excluded_labels(rows, config.label_column, config.excluded_labels)
    labels = rows[config.label_column]

    stratify = _build_stratify_labels(labels, test_size=config.test_size)
    train_rows, test_rows = train_test_split(
        rows,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=stratify,
    )

    train_features, train_metadata = _build_feature_frame(
        train_rows,
        cleaner,
        keyword_resources,
        state_reference_resources,
    )
    test_features, test_metadata = _build_feature_frame(
        test_rows,
        cleaner,
        keyword_resources,
        state_reference_resources,
    )

    artifacts = TrainingMatrixArtifacts(
        feature_columns=tuple(train_features.columns),
        train_features=train_features,
        test_features=test_features,
        train_labels=train_rows[config.label_column].reset_index(drop=True),
        test_labels=test_rows[config.label_column].reset_index(drop=True),
        train_metadata=train_metadata,
        test_metadata=test_metadata,
    )

    if config.output_dir is not None:
        _write_training_outputs(config.output_dir, artifacts)

    return artifacts


def _build_feature_frame(
    rows,
    cleaner: OwnershipRegexCleaner,
    keyword_resources: ClassificationKeywordResources,
    state_reference_resources: StateReferenceResources,
):
    import pandas as pd

    working = rows.reset_index(drop=True).copy()
    owner1 = working["OWN1"].fillna("")
    owner2 = working["OWN2"].fillna("")
    owner1_values = owner1.tolist()
    owner2_values = owner2.tolist()
    cleaned_owner_values: list[str] = []
    for owner1_value, owner2_value in zip(owner1_values, owner2_values, strict=True):
        cleaned_owner_values.append(cleaner.clean_ownership_name(owner1_value, owner2_value))
    cleaned_owner = pd.Series(cleaned_owner_values, name="cleaned_owner")
    structure_frame = build_structure_frame(owner1, owner2).reset_index(drop=True)

    keyword_resolutions = []
    for owner1_value, owner2_value, cleaned_value in zip(
        owner1_values,
        owner2_values,
        cleaned_owner_values,
        strict=True,
    ):
        keyword_resolutions.append(
            resolve_keyword_search(
                cleaned_owner=cleaned_value,
                owner1_value=owner1_value,
                owner2_value=owner2_value,
                keyword_resources=keyword_resources,
                cleaner=cleaner,
                state_reference_resources=state_reference_resources,
            )
        )
    keyword_feature_rows: list[dict[str, object]] = []
    keyword_search_texts: list[str] = []
    for resolution in keyword_resolutions:
        feature_row = resolution.result.to_feature_dict()
        feature_row.update(resolution.state_signal.to_feature_dict())
        keyword_feature_rows.append(feature_row)
        keyword_search_texts.append(resolution.keyword_search_text)
    keyword_frame = pd.DataFrame.from_records(keyword_feature_rows)
    feature_frame = pd.concat([structure_frame, keyword_frame], axis=1)
    feature_frame = _coerce_feature_dtypes(feature_frame)

    metadata = working.copy()
    metadata["cleaned_owner"] = cleaned_owner
    metadata["keyword_search_text"] = pd.Series(keyword_search_texts, name="keyword_search_text")
    return feature_frame, metadata


def _coerce_feature_dtypes(frame):
    bool_columns = [
        column_name
        for column_name in frame.columns
        if str(frame[column_name].dtype) == "bool"
    ]
    if bool_columns:
        frame[bool_columns] = frame[bool_columns].astype("uint8")
    for column_name in ("government_match_count", "non_government_match_count"):
        if column_name in frame.columns:
            frame[column_name] = frame[column_name].astype("uint8")
    return frame


def _validate_training_corpus(corpus, label_column: str) -> None:
    required_columns = {"OWN1", "OWN2", label_column}
    missing = sorted(required_columns.difference(corpus.columns))
    if missing:
        raise KeyError(f"Training corpus is missing required columns: {missing}")


def _filter_excluded_labels(rows, label_column: str, excluded_labels: tuple[str, ...]):
    excluded = {_normalize_label(label) for label in excluded_labels}
    if not excluded:
        return rows
    filtered = rows[~rows[label_column].isin(excluded)].reset_index(drop=True)
    if filtered.empty:
        raise ValueError("Excluded labels removed every row from the training corpus.")
    return filtered


def _build_stratify_labels(labels, test_size: float):
    from math import ceil

    class_counts = labels.value_counts()
    class_count = len(class_counts)
    row_count = len(labels)
    test_row_count = ceil(row_count * test_size) if 0 < test_size < 1 else int(test_size)
    train_row_count = row_count - test_row_count
    if class_counts.empty:
        return None
    if class_counts.min() < 2:
        return None
    if test_row_count < class_count or train_row_count < class_count:
        return None
    return labels


def _normalize_label(value: object) -> str:
    raw_value = "" if value is None else str(value).strip()
    if not raw_value:
        raise ValueError("Training labels must not be blank.")
    try:
        return str(int(float(raw_value)))
    except ValueError:
        return raw_value


def _write_training_outputs(output_dir: Path, artifacts: TrainingMatrixArtifacts) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts.train_metadata.to_csv(output_dir / "train_rows.csv", index=False)
    artifacts.test_metadata.to_csv(output_dir / "test_rows.csv", index=False)
    train_matrix = artifacts.train_features.copy()
    train_matrix["target_label"] = artifacts.train_labels
    test_matrix = artifacts.test_features.copy()
    test_matrix["target_label"] = artifacts.test_labels
    train_matrix.to_csv(output_dir / "train_matrix.csv", index=False)
    test_matrix.to_csv(output_dir / "test_matrix.csv", index=False)


@dataclass(frozen=True, slots=True)
class ModelBenchmarkConfig:
    model_names: tuple[str, ...] = (
        "logistic_regression",
        "random_forest",
        "svm",
        "naive_bayes",
        "hist_gradient_boosting",
    )
    random_state: int = 42


@dataclass(frozen=True, slots=True)
class ModelBenchmarkResult:
    model_name: str
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    weighted_f1: float
    fit_seconds: float
    predict_seconds: float
    train_rows: int
    test_rows: int


def benchmark_models(
    artifacts: TrainingMatrixArtifacts,
    config: ModelBenchmarkConfig | None = None,
):
    import pandas as pd
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    from time import perf_counter

    config = config or ModelBenchmarkConfig()
    results: list[ModelBenchmarkResult] = []

    for model_name in config.model_names:
        model = _build_model(model_name, random_state=config.random_state)

        fit_started = perf_counter()
        model.fit(artifacts.train_features, artifacts.train_labels)
        fit_seconds = perf_counter() - fit_started

        predict_started = perf_counter()
        predictions = model.predict(artifacts.test_features)
        predict_seconds = perf_counter() - predict_started

        results.append(
            ModelBenchmarkResult(
                model_name=model_name,
                accuracy=accuracy_score(artifacts.test_labels, predictions),
                balanced_accuracy=balanced_accuracy_score(artifacts.test_labels, predictions),
                macro_f1=f1_score(artifacts.test_labels, predictions, average="macro"),
                weighted_f1=f1_score(artifacts.test_labels, predictions, average="weighted"),
                fit_seconds=fit_seconds,
                predict_seconds=predict_seconds,
                train_rows=len(artifacts.train_labels),
                test_rows=len(artifacts.test_labels),
            )
        )

    return pd.DataFrame([asdict(result) for result in results])


def _build_model(model_name: str, *, random_state: int):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.svm import LinearSVC

    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=2000, random_state=random_state)
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
        )
    if model_name == "svm":
        return LinearSVC(random_state=random_state, dual=False, max_iter=5000)
    if model_name == "naive_bayes":
        return MultinomialNB()
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=random_state)
    raise KeyError(f"Unsupported model benchmark target: {model_name}")
