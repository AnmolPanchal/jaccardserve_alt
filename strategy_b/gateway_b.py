"""
Strategy B gateway: JaccardServe matching + same-position alignment filter.

Wraps JaccardServeGateway (the matching layer) and adds position-alignment
filtering. Only requests where the matched span sits at the same absolute
token offset in both donor and target are declared Strategy B candidates.
These are the cases where donor KV blocks can be injected directly with no
RoPE re-rotation.
"""

import os
import sys
from dataclasses import dataclass
from typing import Callable, Optional

_JACCARDSERVE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "jaccardserve")
)
if os.path.isdir(_JACCARDSERVE_ROOT) and _JACCARDSERVE_ROOT not in sys.path:
    sys.path.insert(0, _JACCARDSERVE_ROOT)

from jaccardserve.gateway import JaccardServeGateway  # type: ignore
from jaccardserve.banded_lsh import BandingConfig  # type: ignore

from .position_filter import AlignedMatch


@dataclass
class GatewayBResult:
    request_id: str
    target_tokens: list
    has_injection: bool = False
    aligned_match: Optional[AlignedMatch] = None


@dataclass
class GatewayBStats:
    total: int = 0
    js_hits: int = 0        # JaccardServe found a candidate above threshold
    aligned_hits: int = 0   # Candidate was position-aligned (Strategy B fires)
    misses: int = 0         # No hit or not aligned


class GatewayB:
    """
    Strategy B gateway.

    Args:
        tokenizer: str -> list[int]. Same signature as JaccardServeGateway.
        jaccard_threshold: Minimum Jaccard similarity for a match.
        num_bands: LSH banding parameter (b).
        rows_per_band: LSH rows per band (r).
        shingle_width: Token n-gram width.
        position_tolerance: Allowable absolute-position shift (tokens).
            0 = exact same-position only (minimal Strategy B).
    """

    def __init__(
        self,
        tokenizer: Callable,
        jaccard_threshold: float = 0.5,
        num_bands: int = 20,
        rows_per_band: int = 4,
        shingle_width: int = 5,
        position_tolerance: int = 0,
    ):
        banding = BandingConfig(num_bands=num_bands, rows_per_band=rows_per_band)
        self._js = JaccardServeGateway(
            tokenizer=tokenizer,
            shingle_width=shingle_width,
            banding=banding,
            jaccard_threshold=jaccard_threshold,
        )
        self._position_tolerance = position_tolerance
        # request_id -> token_ids (for building AlignedMatch objects)
        self._token_cache: dict[str, list] = {}
        self.stats = GatewayBStats()

    def process(self, request_id: str, prompt: str) -> GatewayBResult:
        self.stats.total += 1

        # Run the full JaccardServe matching pipeline
        plan, token_ids = self._js.match(prompt)
        token_ids = list(token_ids)

        # Always register this request as a potential future donor
        self._js.register(request_id, token_ids, worker_id="w0")
        self._token_cache[request_id] = token_ids

        if plan.donor_request_id is None or plan.matched_target_span is None:
            self.stats.misses += 1
            return GatewayBResult(request_id=request_id, target_tokens=token_ids)

        self.stats.js_hits += 1

        target_start, target_end = plan.matched_target_span
        donor_start, donor_end   = plan.matched_donor_span

        # Position-alignment check: span must start at the same absolute offset
        if abs(target_start - donor_start) > self._position_tolerance:
            self.stats.misses += 1
            return GatewayBResult(request_id=request_id, target_tokens=token_ids)

        # Fetch donor tokens from our cache (registered on a prior call)
        donor_tokens = self._token_cache.get(plan.donor_request_id)
        if donor_tokens is None:
            self.stats.misses += 1
            return GatewayBResult(request_id=request_id, target_tokens=token_ids)

        self.stats.aligned_hits += 1
        aligned = AlignedMatch(
            donor_id=plan.donor_request_id,
            donor_tokens=donor_tokens,
            target_tokens=token_ids,
            span_start=target_start,   # same as donor_start for aligned matches
            span_end=target_end,
            jaccard=plan.measured_jaccard,
        )
        return GatewayBResult(
            request_id=request_id,
            target_tokens=token_ids,
            has_injection=True,
            aligned_match=aligned,
        )
