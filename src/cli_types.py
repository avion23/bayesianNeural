import argparse


def optional_positive_int(value: str | int | None) -> int | None:
    """Parse a positive row limit, with all/none/zero meaning unlimited."""
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if normalized in {"all", "none", "0"}:
        return None
    try:
        parsed = int(normalized)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "must be a positive integer or one of: all, none, 0"
        ) from error
    if parsed < 1:
        raise argparse.ArgumentTypeError(
            "must be a positive integer or one of: all, none, 0"
        )
    return parsed
