from __future__ import annotations

from ..keywords.keyword_resources import ClassificationKeywordResources
from ..schemas.results import HardGateResult


def evaluate_hard_gate(
    owner1: str,
    owner2: str,
    keyword_resources: ClassificationKeywordResources,
) -> HardGateResult:
    """Lock a class before model scoring: -99 for an empty owner, else the first hard-matched keyword's OWNCD."""
    combined_text = " ".join(part for part in (owner1, owner2) if part).strip()
    if not combined_text:
        return HardGateResult(assigned_class=-99, reason="explicit_unavailable_owner", locked=True)
    for definition in keyword_resources.hard_match_definitions((owner1, owner2)):
        if definition.owncd is not None:
            return HardGateResult(
                assigned_class=definition.owncd,
                reason=f"hard_match:{definition.name}",
                locked=True,
            )
    return HardGateResult()
