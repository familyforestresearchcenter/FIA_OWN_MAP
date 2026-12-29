from __future__ import annotations

_GEOGRAPHIC_PREFIX_TOKENS = {
    "EAST",
    "ISLAND",
    "LAKE",
    "MOUNT",
    "MT",
    "NORTH",
    "PORT",
    "SOUTH",
    "WEST",
}


def has_port_authority_pattern(raw_keyword_text: str) -> bool:
    tokens = set(raw_keyword_text.split())
    return "PORT" in tokens and "AUTHORITY" in tokens


def build_no_match_hint_texts(
    owner1_value: str,
    owner2_value: str,
    raw_keyword_text: str,
) -> tuple[str, ...]:
    """Candidate texts to re-search when no keyword matched; each appends the agency phrase the name implies."""
    hints: list[str] = []
    if _has_fish_and_wildlife_pattern(raw_keyword_text):
        hints.append(f"{raw_keyword_text} FISH AND WILDLIFE")
    elif _has_fish_and_game_pattern(raw_keyword_text):
        hints.append(f"{raw_keyword_text} FISH AND GAME")
    if _looks_like_commonwealth_fragment(owner1_value, owner2_value, raw_keyword_text):
        hints.append(f"{raw_keyword_text} COMMONWEALTH OF")
    elif _looks_like_town_fragment(owner1_value, owner2_value, raw_keyword_text):
        hints.append(f"{raw_keyword_text} TOWN OF")
    unique_hints: list[str] = []
    for hint in hints:
        if hint not in unique_hints:
            unique_hints.append(hint)
    return tuple(unique_hints)


def _has_fish_and_wildlife_pattern(raw_keyword_text: str) -> bool:
    tokens = set(raw_keyword_text.split())
    return "FISH" in tokens and "WILDLIFE" in tokens


def _has_fish_and_game_pattern(raw_keyword_text: str) -> bool:
    tokens = set(raw_keyword_text.split())
    return "FISH" in tokens and "GAME" in tokens


def _looks_like_commonwealth_fragment(
    owner1_value: str,
    owner2_value: str,
    raw_keyword_text: str,
) -> bool:
    # Reversed state format such as "COMM, MASSACHUSETTS OF" is a state owner, not a town.
    if str(owner2_value).strip():
        return False
    normalized_owner1 = " ".join(str(owner1_value).upper().split())
    if "," not in normalized_owner1 or not normalized_owner1.endswith(" OF"):
        return False
    tokens = raw_keyword_text.split()
    return len(tokens) >= 2 and tokens[0] in {"COMM", "COMMONWEALTH"}


def _looks_like_town_fragment(
    owner1_value: str,
    owner2_value: str,
    raw_keyword_text: str,
) -> bool:
    if str(owner2_value).strip():
        return False
    normalized_owner1 = " ".join(str(owner1_value).upper().split())
    if "," not in normalized_owner1:
        return False
    if not (normalized_owner1.endswith(" T") or normalized_owner1.endswith(" OF")):
        return False
    tokens = raw_keyword_text.split()
    if len(tokens) < 2 or len(tokens) > 3:
        return False
    return normalized_owner1.endswith(" OF") or tokens[0] in _GEOGRAPHIC_PREFIX_TOKENS
