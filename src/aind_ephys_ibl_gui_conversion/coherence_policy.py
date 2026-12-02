"""Shared selection policy for optional surface coherency."""

from collections.abc import Iterable
from typing import Literal


def coherence_block_status(
    source: str, roles: Iterable[str]
) -> Literal["available", "omitted", "unavailable"]:
    """Omit surface QC for main-only data without guessing unknown roles.

    Other unavailable requests remain errors. In particular, an empty input
    set or unresolved recording roles must not masquerade as main-only data.
    """
    available = set(roles)
    if source == "all" or source in available:
        return "available"
    if source == "surface" and available == {"main"}:
        return "omitted"
    return "unavailable"
