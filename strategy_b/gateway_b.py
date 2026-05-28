"""
Strategy B gateway: JaccardServe matching layer + same-position KV reuse.

This wraps the original JaccardServe gateway and adds the Strategy B filter.
When a match is found, it checks for position alignment before attempting
KV injection. Non-aligned matches fall through to normal prefill.

Usage:
    from strategy_b.gateway_b import GatewayB, GatewayBStats

    gw = GatewayB(tokenizer=tok_fn, jaccard_threshold=0.5, ...)
    result = gw.process(request_id, prompt_str)
    if result.has_injection:
        # use result.injection_plan with engine_b
    else:
        # normal prefill with result.target_tokens
"""

import sys
import os
from dataclasses import dataclass, field
from typing import Optional, Callable

# JaccardServe matching layer lives in the sibling repo.
# Add it to path when running from within jaccardserve_alt.
_JS_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "jaccardserve")
if os.path.isdir(_JS_ROOT) and _JS_ROOT not in sys.path:
    sys.path.insert(0, os.path.dirname(_JS_ROOT))

from jaccardserve.gateway import JaccardServeGateway  # type: ignore

from .position_filter import MatchResult, filter_to_aligned, AlignedMatch
from .block_injector import InjectionPlan, build_injection_plan


@dataclass
class GatewayBResult:
    request_id: str
    target_tokens: list[int]
    has_injection: bool = False
    aligned_match: Optional[AlignedMatch] = None
    injection_plan: Optional[InjectionPlan] = None  # None until donor blocks are known


@dataclass
class GatewayBStats:
    total: int = 0
    js_hits: int = 0          # JaccardServe found a match
    aligned_hits: int = 0     # Match was position-aligned (Strategy B fires)
    misses: int = 0           # No JS match or not aligned


class GatewayB:
    """
    Strategy B gateway.

    Wraps JaccardServe's matching layer and adds position-alignment filtering.
    The block injection step (build_injection_plan) is deferred until the caller
    provides the donor's physical block mapping; this gateway handles the
    match detection and alignment check only.

    Args:
        tokenizer: Callable str -> list[int].  Same signature as JaccardServeGateway.
        jaccard_threshold: Minimum Jaccard similarity for a match.
        num_bands: LSH banding parameter.
        rows_per_band: LSH rows per band.
        shingle_width: Token n-gram width for shingling.
        position_tolerance: Allowable position shift (tokens) for alignment check.
            0 = exact same-position only (minimal Strategy B).
    """

    def __init__(
        self,
        tokenizer: Callable[[str], list[int]],
        jaccard_threshold: float = 0.5,
        num_bands: int = 20,
        rows_per_band: int = 4,
        shingle_width: int = 5,
        position_tolerance: int = 0,
    ):
        self._js = JaccardServeGateway(
            tokenizer=tokenizer,
            jaccard_threshold=jaccard_threshold,
            num_bands=num_bands,
            rows_per_band=rows_per_band,
            shingle_width=shingle_width,
        )
        self._position_tolerance = position_tolerance
        self._donor_tokens: dict[str, list[int]] = {}  # request_id -> tokens
        self.stats = GatewayBStats()

    def process(self, request_id: str, prompt: str) -> GatewayBResult:
        """
        Process an incoming request.

        Returns a GatewayBResult. If has_injection=True, the caller should
        obtain the donor's physical block mapping and call build_injection_plan.
        """
        self.stats.total += 1

        target_tokens = self._js.tokenize(prompt)

        # Query the JaccardServe matching layer
        js_result = self._js.lookup(prompt)

        if js_result is None:
            self.stats.misses += 1
            self._register_donor(request_id, target_tokens)
            return GatewayBResult(request_id=request_id, target_tokens=target_tokens)

        self.stats.js_hits += 1
        donor_id = js_result["donor_id"]
        donor_tokens = self._donor_tokens.get(donor_id, [])

        raw_match = MatchResult(
            donor_id=donor_id,
            donor_tokens=donor_tokens,
            target_tokens=target_tokens,
            span_start=js_result["span_start"],
            span_end=js_result["span_end"],
            jaccard=js_result["jaccard"],
        )

        aligned = filter_to_aligned(raw_match, tolerance=self._position_tolerance)

        if aligned is None:
            self.stats.misses += 1
            self._register_donor(request_id, target_tokens)
            return GatewayBResult(request_id=request_id, target_tokens=target_tokens)

        self.stats.aligned_hits += 1
        self._register_donor(request_id, target_tokens)
        return GatewayBResult(
            request_id=request_id,
            target_tokens=target_tokens,
            has_injection=True,
            aligned_match=aligned,
        )

    def _register_donor(self, request_id: str, tokens: list[int]) -> None:
        self._donor_tokens[request_id] = tokens
        # Also register with the underlying JaccardServe index
        self._js.register(request_id)
