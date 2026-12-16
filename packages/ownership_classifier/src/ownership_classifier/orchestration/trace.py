from __future__ import annotations

from dataclasses import dataclass, field

from ..schemas.results import TraceEvent


@dataclass(slots=True)
class TraceRecorder:
    events: list[TraceEvent] = field(default_factory=list)

    def record(self, stage: str, message: str, **details: object) -> None:
        self.events.append(TraceEvent(stage=stage, message=message, details=details))

