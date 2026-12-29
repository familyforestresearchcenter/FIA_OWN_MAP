def normalize_whitespace(value: str | None) -> str:
    return " ".join(str(value or "").strip().split())


def join_parts(*parts: str) -> str:
    return " ".join(part for part in parts if part).strip()
