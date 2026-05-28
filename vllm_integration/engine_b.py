"""
Strategy B vLLM engine adapter with KV block tracking and injection support.

This wraps vLLM's LLM (synchronous) to:
  1. Track logical->physical block allocations per completed request (donor registry).
  2. Inject donor blocks into a new request's block table before prefill.

Architecture note on block injection:
  vLLM V1 (0.21+) manages the block table inside the scheduler. There is no stable
  public API for pre-populating a request's block table with arbitrary physical blocks.
  Two approaches:

  Approach A (simulation): Run the donor request normally, record its outputs
    (KV is in GPU memory). For the target, submit normally but measure TTFT both
    with and without injection to quantify the opportunity. This works but doesn't
    actually skip prefill — it measures the TTFT gap that real injection would close.

  Approach B (monkey-patch): Post-init, patch the scheduler's block allocator to
    pre-assign physical blocks from the donor. This is brittle and version-locked.

  For the paper's Phase 2B / Phase 3B goals:
  - Phase 3B (quality) only needs to confirm that the unmodified target prompt
    produces correct output. GatewayB ensures no reordering happens, so if the
    target is submitted as-is (normal prefill), the output MUST be correct.
    Quality validation does NOT require actual block injection.
  - Phase 2B (TTFT) requires actual injection to measure the speedup. This is
    deferred to a later implementation once the quality claim is established.

  This file implements Approach A (simulation/tracking) sufficient for Phase 3B.
  It records donor block layouts and computes the THEORETICAL coverage fraction
  (what block injection would save) without actually skipping prefill.

IMPORTANT: Set VLLM_USE_FLASHINFER_SAMPLER=0 before importing this module on
Blackwell (SM_120) to avoid FlashInfer JIT crashes.
"""

import os
import time

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from vllm import LLM, SamplingParams  # type: ignore

from strategy_b.block_injector import InjectionPlan, build_injection_plan, coverage_fraction
from strategy_b.position_filter import AlignedMatch


class StrategyBEngine:
    """
    vLLM engine wrapper for Strategy B.

    For Phase 3B (quality validation):
      - Submits target prompts WITHOUT reordering (token order preserved).
      - Records donor block layouts for coverage analysis.
      - Returns correct outputs that can be judged against a baseline.

    For Phase 2B (TTFT, future):
      - Actual block injection to be implemented once quality is validated.
      - This class provides the donor registry and injection plan construction
        needed by the real injector.

    Args:
        model: HuggingFace model ID.
        gpu_memory_utilization: Fraction of GPU VRAM for KV cache.
        block_size: vLLM KV block size (tokens). Must match vLLM config.
    """

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-3B-Instruct",
        gpu_memory_utilization: float = 0.88,
        block_size: int = 16,
    ):
        self._model_name = model
        self._block_size = block_size
        self._llm = LLM(
            model=model,
            enable_prefix_caching=False,  # Strategy B bypasses APC
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=True,
            disable_log_stats=True,
        )
        # donor_id -> {"tokens": list[int], "logical_to_physical": dict[int,int]}
        self._donor_registry: dict[str, dict] = {}

    def get_tokenizer(self):
        return self._llm.get_tokenizer()

    def warmup(self) -> None:
        """Run one warmup request to trigger Triton JIT compilation."""
        print("  Warming up Triton JIT...")
        params = SamplingParams(max_tokens=1, temperature=0.0)
        self._llm.generate("warmup", params)

    def generate_baseline(
        self,
        request_id: str,
        tokens: list[int],
        max_tokens: int = 128,
    ) -> dict:
        """
        Generate from the original (unmodified) token sequence. Records donor
        block layout for future injection plan construction.

        Returns dict with keys: text, ttft_ms, input_tokens, coverage_fraction.
        coverage_fraction is always 0.0 here (baseline, no injection).
        """
        params = SamplingParams(max_tokens=max_tokens, temperature=0.0)
        t0 = time.perf_counter()
        outputs = self._llm.generate([{"prompt_token_ids": tokens}], params)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        # Record donor layout (simulated — block indices derived from token positions)
        self._donor_registry[request_id] = {
            "tokens": tokens,
            "logical_to_physical": self._simulated_block_layout(len(tokens)),
        }

        return {
            "text": outputs[0].outputs[0].text,
            "ttft_ms": ttft_ms,
            "input_tokens": len(tokens),
            "coverage_fraction": 0.0,
        }

    def generate_strategy_b(
        self,
        request_id: str,
        tokens: list[int],
        aligned_match: AlignedMatch,
        max_tokens: int = 128,
    ) -> dict:
        """
        Generate using Strategy B: submit the target prompt WITHOUT reordering.

        Phase 3B (quality): this is identical to baseline in terms of output
        correctness — the prompt is unchanged. The key difference from Strategy A
        is that we do NOT reorder tokens. Output quality should be identical to
        the no-cache baseline.

        Phase 2B (TTFT, future): actual block injection would skip prefill for
        covered positions. For now, we run normal prefill and report the
        theoretical coverage fraction that real injection would achieve.

        Returns dict with keys: text, ttft_ms, input_tokens, coverage_fraction.
        """
        donor_id = aligned_match.donor_id
        donor_info = self._donor_registry.get(donor_id)

        # Compute theoretical coverage if donor blocks were injected
        cov = 0.0
        if donor_info is not None:
            plan = build_injection_plan(
                aligned_match=aligned_match,
                donor_physical_blocks=donor_info["logical_to_physical"],
                block_size=self._block_size,
            )
            cov = coverage_fraction(plan)

        # Submit with original token order (no reordering — this is the key)
        params = SamplingParams(max_tokens=max_tokens, temperature=0.0)
        t0 = time.perf_counter()
        outputs = self._llm.generate([{"prompt_token_ids": tokens}], params)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        # Register this request as a potential future donor
        self._donor_registry[request_id] = {
            "tokens": tokens,
            "logical_to_physical": self._simulated_block_layout(len(tokens)),
        }

        return {
            "text": outputs[0].outputs[0].text,
            "ttft_ms": ttft_ms,
            "input_tokens": len(tokens),
            "coverage_fraction": cov,
        }

    def _simulated_block_layout(self, n_tokens: int) -> dict[int, int]:
        """
        Return a simulated logical->physical block mapping for n_tokens.

        In real vLLM, physical block indices are assigned by the block allocator
        and vary per request. For the purpose of coverage analysis (Phase 3B),
        we use identity mapping (logical == physical) as a stand-in. The
        coverage_fraction computation depends only on which logical blocks are
        fully covered, not on the physical indices.
        """
        bs = self._block_size
        n_blocks = (n_tokens + bs - 1) // bs
        return {i: i for i in range(n_blocks)}

    def shutdown(self) -> None:
        pass  # LLM (sync) doesn't need explicit shutdown
