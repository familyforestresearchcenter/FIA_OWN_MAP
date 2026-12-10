from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True, slots=True)
class RuntimeSettings:
    num_processes: int
    classification_chunk_size: int = 1000
    environment_label: str = "local"

    @classmethod
    def from_system(
        cls,
        *,
        cpu_total: int | None = None,
        environment_label: str = "local",
        classification_chunk_size: int = 1000,
    ) -> "RuntimeSettings":
        resolved_cpu_total = cpu_total or (os.cpu_count() or 1)
        process_count = max(1, resolved_cpu_total - 1)
        return cls(
            num_processes=process_count,
            classification_chunk_size=classification_chunk_size,
            environment_label=environment_label,
        )

    def validate(self) -> tuple[str, ...]:
        errors: list[str] = []
        if self.num_processes <= 0:
            errors.append("num_processes must be positive")
        if self.classification_chunk_size <= 0:
            errors.append("classification_chunk_size must be positive")
        return tuple(errors)
