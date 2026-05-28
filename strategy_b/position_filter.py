"""
Filter JaccardServe match results to same-position-only matches.

A "same-position match" means the matched token span starts at the same absolute token
index in both the donor prompt and the target prompt. In this case, the donor's KV for
those positions can be reused directly — no RoPE re-rotation is needed because the
positions haven't moved.

This is the minimal Strategy B restriction that sidesteps all RoPE math.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class MatchResult:
    donor_id: str
    donor_tokens: list[int]
    target_tokens: list[int]
    span_start: int    # absolute token index where the matched span starts (donor)
    span_end: int      # exclusive end (donor)
    jaccard: float

    @property
    def span_len(self) -> int:
        return self.span_end - self.span_start


@dataclass
class AlignedMatch:
    """A match where the span occupies the same absolute positions in donor and target."""
    donor_id: str
    donor_tokens: list[int]
    target_tokens: list[int]
    span_start: int
    span_end: int
    jaccard: float


def find_span_in_target(
    target_tokens: list[int],
    span_tokens: list[int],
    expected_start: int,
    tolerance: int = 0,
) -> Optional[int]:
    """
    Return the start index of span_tokens in target_tokens if it appears at
    expected_start ± tolerance. Returns None if not found within that window.

    tolerance=0 enforces exact same-position match (the minimal Strategy B case).
    A small tolerance > 0 allows for one-off alignment differences (e.g., BOS token
    presence differences between donor and target), but increases RoPE error.
    """
    lo = max(0, expected_start - tolerance)
    hi = min(len(target_tokens) - len(span_tokens), expected_start + tolerance)

    for start in range(lo, hi + 1):
        if target_tokens[start : start + len(span_tokens)] == span_tokens:
            return start
    return None


def filter_to_aligned(
    match: MatchResult,
    tolerance: int = 0,
) -> Optional[AlignedMatch]:
    """
    Return an AlignedMatch if the matched span from the donor also appears at
    the same absolute position in the target, else None.

    Args:
        match: Raw match result from the JaccardServe gateway.
        tolerance: Allowable position shift (tokens). 0 = exact same-position only.
    """
    span_tokens = match.donor_tokens[match.span_start : match.span_end]

    target_start = find_span_in_target(
        match.target_tokens,
        span_tokens,
        expected_start=match.span_start,
        tolerance=tolerance,
    )

    if target_start is None:
        return None

    return AlignedMatch(
        donor_id=match.donor_id,
        donor_tokens=match.donor_tokens,
        target_tokens=match.target_tokens,
        span_start=target_start,
        span_end=target_start + len(span_tokens),
        jaccard=match.jaccard,
    )
