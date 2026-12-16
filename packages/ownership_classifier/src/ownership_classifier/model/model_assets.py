from __future__ import annotations

from dataclasses import dataclass, field
from importlib.resources import files
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True, slots=True)
class ClassificationModelAssets:
    package_version: str = "0.1.0"
    model_name: str | None = None
    model_version: str | None = None
    feature_schema_version: str | None = None
    training_data_version: str | None = None
    model_path: Path | None = None
    feature_schema: tuple[str, ...] = ()
    label_map: Mapping[int, str] = field(default_factory=dict)
    class_order: tuple[int, ...] = ()
    class_coefficients: tuple[tuple[float, ...], ...] = ()
    class_intercepts: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "label_map", MappingProxyType(dict(self.label_map)))
        object.__setattr__(self, "feature_schema", tuple(self.feature_schema))
        object.__setattr__(self, "class_order", tuple(int(label) for label in self.class_order))
        object.__setattr__(
            self,
            "class_coefficients",
            tuple(tuple(float(value) for value in row) for row in self.class_coefficients),
        )
        object.__setattr__(
            self,
            "class_intercepts",
            tuple(float(value) for value in self.class_intercepts),
        )

    @classmethod
    def empty(cls) -> "ClassificationModelAssets":
        return cls(
            model_name="logistic_regression",
            model_version="empty",
            feature_schema_version="empty",
            training_data_version="unassigned",
            label_map={25: "federal", 31: "state", 32: "local", 41: "corporate", 42: "conservation", 43: "nonprofit", 45: "family"},
        )

    @classmethod
    def from_default_bundle(cls) -> "ClassificationModelAssets":
        return cls.from_json(default_model_bundle_path())

    @classmethod
    def from_json(cls, path: str | Path) -> "ClassificationModelAssets":
        source_path = Path(path)
        payload = json.loads(source_path.read_text(encoding="utf-8-sig"))
        label_map = {
            int(raw_label): str(raw_name)
            for raw_label, raw_name in dict(payload.get("label_map") or {}).items()
        }
        return cls(
            package_version=str(payload.get("package_version") or "0.1.0"),
            model_name=str(payload.get("model_name") or "logistic_regression"),
            model_version=str(payload.get("model_version") or "").strip() or None,
            feature_schema_version=str(payload.get("feature_schema_version") or "").strip() or None,
            training_data_version=str(payload.get("training_data_version") or "").strip() or None,
            model_path=source_path,
            feature_schema=tuple(str(name) for name in payload.get("feature_schema") or ()),
            label_map=label_map,
            class_order=tuple(int(label) for label in payload.get("class_order") or ()),
            class_coefficients=tuple(
                tuple(float(value) for value in row)
                for row in payload.get("class_coefficients") or ()
            ),
            class_intercepts=tuple(float(value) for value in payload.get("class_intercepts") or ()),
        )

    def can_score(self) -> bool:
        if not (self.model_path and self.model_path.exists()):
            return False
        if not self.feature_schema or not self.label_map or not self.class_order:
            return False
        if len(self.class_order) != len(self.class_coefficients):
            return False
        if len(self.class_order) != len(self.class_intercepts):
            return False
        return all(len(row) == len(self.feature_schema) for row in self.class_coefficients)

    def validate_exists(self) -> tuple[str, ...]:
        errors: list[str] = []
        if not self.feature_schema:
            errors.append("feature_schema is required")
        if not self.label_map:
            errors.append("label_map is required")
        if not self.class_order:
            errors.append("class_order is required")
        if not self.class_coefficients:
            errors.append("class_coefficients are required")
        if not self.class_intercepts:
            errors.append("class_intercepts are required")
        if self.model_path is None:
            errors.append("model_path is required")
        elif not self.model_path.exists():
            errors.append(f"model_path does not exist: {self.model_path}")
        if self.class_coefficients and any(len(row) != len(self.feature_schema) for row in self.class_coefficients):
            errors.append("class_coefficients must align with feature_schema")
        if self.class_order and len(self.class_order) != len(self.class_intercepts):
            errors.append("class_order and class_intercepts must be the same length")
        if self.class_order and len(self.class_order) != len(self.class_coefficients):
            errors.append("class_order and class_coefficients must be the same length")
        return tuple(errors)

    def aligned_feature_vector(self, feature_values: Mapping[str, object]) -> tuple[float, ...]:
        missing = [name for name in self.feature_schema if name not in feature_values]
        if missing:
            raise ValueError(f"Feature values are missing model schema features: {missing}")
        return tuple(float(feature_values[feature_name]) for feature_name in self.feature_schema)


def default_model_bundle_path() -> Path:
    return Path(files("ownership_classifier").joinpath("package_data", "default_logistic_regression_bundle.json"))
