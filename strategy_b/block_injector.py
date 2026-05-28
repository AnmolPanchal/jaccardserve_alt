"""
Strategy B block injection interface.

This module defines how Strategy B injects donor KV blocks into the target request's
block table. The actual injection requires vLLM internals access; this file provides:
  1. The data structure describing what to inject (InjectionPlan)
  2. A simulation path for unit testing without a live vLLM instance
  3. The real injection hook for use with the patched vLLM engine (engine_b.py)

Background: vLLM allocates KV cache in fixed-size blocks (default 16 tokens/block).
Each block holds K and V tensors for all layers and all heads for those token positions.
When we pre-populate a target request's block table with donor blocks, vLLM only needs
to compute prefill for positions NOT covered by the injected blocks.

For same-position matches (Strategy B minimal):
  - Donor block at physical index P covers tokens [b*16, (b+1)*16).
  - Because donor and target share the same absolute span [span_start, span_end),
    and the span is span_start-aligned to the block grid, P can be directly mapped
    into the target's logical slot.
  - No RoPE correction is needed: token at absolute position i has the same RoPE
    encoding in both donor and target.

Block-boundary alignment:
  The matched span [span_start, span_end) typically does not align to block boundaries.
  We only inject blocks that are FULLY covered by the span (both endpoints inside the
  span). Partial blocks at the boundaries are prefilled normally to avoid using KV
  computed with a partially-different prefix.

  Fully covered block b: span_start <= b*BS and (b+1)*BS <= span_end
  where BS = block_size.
"""

from dataclasses import dataclass, field


@dataclass
class InjectionPlan:
    """
    Describes which donor KV blocks to inject and where.

    logical_to_physical: maps target logical block index -> donor physical block index
      for each block that is fully covered by the aligned matched span.

    prefill_positions: sorted list of token positions the target must prefill from
      scratch (everything NOT covered by an injected block).
    """
    donor_id: str
    target_tokens: list[int]
    span_start: int
    span_end: int
    logical_to_physical: dict[int, int]   # logical block idx -> donor physical block idx
    prefill_positions: list[int]
    block_size: int = 16


def build_injection_plan(
    aligned_match,              # AlignedMatch from position_filter
    donor_physical_blocks: dict[int, int],  # logical block idx -> physical block idx (donor)
    block_size: int = 16,
) -> InjectionPlan:
    """
    Construct an InjectionPlan for a same-position aligned match.

    Args:
        aligned_match: AlignedMatch with span_start, span_end, target_tokens.
        donor_physical_blocks: The donor request's logical-to-physical block mapping,
            as recorded by the block tracker in engine_b.py.
        block_size: vLLM KV block size in tokens (default 16).

    Returns:
        InjectionPlan with logical_to_physical and prefill_positions filled in.
    """
    span_start = aligned_match.span_start
    span_end = aligned_match.span_end
    n_target = len(aligned_match.target_tokens)

    logical_to_physical: dict[int, int] = {}
    covered: set[int] = set()

    # Find fully-covered blocks
    for logical_idx, phys_idx in donor_physical_blocks.items():
        block_token_start = logical_idx * block_size
        block_token_end = block_token_start + block_size
        if span_start <= block_token_start and block_token_end <= span_end:
            logical_to_physical[logical_idx] = phys_idx
            covered.update(range(block_token_start, min(block_token_end, n_target)))

    # Positions the target must prefill
    prefill_positions = [i for i in range(n_target) if i not in covered]

    return InjectionPlan(
        donor_id=aligned_match.donor_id,
        target_tokens=aligned_match.target_tokens,
        span_start=span_start,
        span_end=span_end,
        logical_to_physical=logical_to_physical,
        prefill_positions=prefill_positions,
        block_size=block_size,
    )


def coverage_fraction(plan: InjectionPlan) -> float:
    """Return fraction of target tokens covered by injected blocks."""
    n = len(plan.target_tokens)
    if n == 0:
        return 0.0
    covered = n - len(plan.prefill_positions)
    return covered / n
