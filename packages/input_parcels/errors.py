from __future__ import annotations

import json


class StateInputError(ValueError):
    def __init__(self, reason: str, message: str, **details: object) -> None:
        super().__init__(message)
        self.details = {"reason": reason, "error_message": " ".join(message.split())[:500], **details}


def state_input_failure_details(error: Exception) -> dict:
    details = {
        "exception_type": type(error).__name__, "reason": "source_operation_failed",
        "error_message": "Source data could not be read or prepared; inspect the recorded county and phase.",
    }
    if isinstance(error, StateInputError):
        details.update(error.details)
    elif isinstance(error, json.JSONDecodeError):
        details.update(reason="invalid_manifest_json", error_message="Prepared input manifest is not valid JSON.")
    elif isinstance(error, OSError):
        details.update(reason="input_io_failed", error_message="Input could not be read or written; check its availability, permissions, and free space.")
    return details
