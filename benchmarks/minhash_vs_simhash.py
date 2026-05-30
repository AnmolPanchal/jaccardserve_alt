"""
CPU benchmark: MinHash (Jaccard) vs SimHash (cosine) for position-aligned matching.

This is the core empirical question of the Strategy B paper:
  For position-aligned KV reuse opportunities specifically, does MinHash
  outperform SimHash? And what does each method's false-positive landscape
  look like for this task?

Method definitions
------------------
MinHash/Jaccard:
  Token shingles → MinHash signature → banded LSH → exact Jaccard verification
  Similarity = Jaccard(shingle_set_A, shingle_set_B)
  Captures: lexical near-duplication (same tokens, possibly reordered)

SimHash/Cosine (simulated, same as jaccardserve baseline/semsharekv_simulator):
  Token IDs → random-projection embedding → SimHash bit-string → Hamming lookup
  Similarity = cosine(embed_A, embed_B)  [approximated by SimHash]
  Captures: semantic similarity via embedding geometry

Ground truth for this comparison:
  A match is "position-aligned" if the matched token span sits at the same
  absolute position in both donor and target. These are the only matches
  usable for Strategy B without RoPE re-rotation.

Expected result:
  MinHash should dominate on position-aligned matches because:
  - Lexical overlap is a direct prerequisite for KV block identity
  - Templated prompts share exact token spans → Jaccard is high
  - SimHash on synthetic embeddings cannot detect exact token overlap reliably

Run:
    python benchmarks/minhash_vs_simhash.py
"""

import csv
import os
import sys
import statistics
import hashlib

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_JS   = os.path.abspath(os.path.join(_ROOT, "..", "jaccardserve"))
for p in (_ROOT, _JS):
    if p not in sys.path:
        sys.path.insert(0, p)

RESULTS_DIR = os.path.join(_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ------------------------------------------------------------------
# SimHash baseline (matches semsharekv_simulator approach)
# ------------------------------------------------------------------

class SimHashMatcher:
    """
    SimHash on random-projection embeddings of token IDs.
    Reproduces the SemShareKV matching mechanism with synthetic embeddings
    (no GPU / no real model embeddings needed for comparison).
    """

    def __init__(self, embed_dim: int = 64, num_bits: int = 128, threshold: float = 0.80):
        rng = np.random.default_rng(42)
        self._proj = rng.standard_normal((65536, embed_dim)).astype(np.float32)
        self._rp   = rng.standard_normal((embed_dim, num_bits)).astype(np.float32)
        self._thresh = threshold
        self._index: dict[str, tuple[np.ndarray, list]] = {}  # id -> (bits, tokens)

    def _embed(self, token_ids: list) -> np.ndarray:
        vecs = self._proj[np.array(token_ids) % 65536]
        return vecs.mean(axis=0)

    def _simhash_bits(self, token_ids: list) -> np.ndarray:
        emb = self._embed(token_ids)
        return (emb @ self._rp > 0).astype(np.uint8)

    def _cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def match(self, request_id: str, token_ids: list):
        """Return (donor_id, cosine_sim, shared_start, shared_end) or None."""
        if not self._index:
            self._index[request_id] = (self._simhash_bits(token_ids), token_ids)
            return None

        emb_q = self._embed(token_ids)
        best_id, best_sim = None, self._thresh
        for did, (_, dtoks) in self._index.items():
            sim = self._cosine(emb_q, self._embed(dtoks))
            if sim > best_sim:
                best_sim, best_id = sim, did

        self._index[request_id] = (self._simhash_bits(token_ids), token_ids)
        if best_id is None:
            return None

        donor_toks = self._index[best_id][1]
        # Find position-aligned span: longest common substring at same position
        span = _aligned_span(token_ids, donor_toks)
        return (best_id, best_sim, span)


def _aligned_span(target: list, donor: list) -> tuple | None:
    """Return (start, end) of the longest run where target[i] == donor[i], or None."""
    best_start, best_len = 0, 0
    cur_start, cur_len = 0, 0
    for i in range(min(len(target), len(donor))):
        if target[i] == donor[i]:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len
                best_start = cur_start
        else:
            cur_len = 0
    if best_len < 5:  # minimum meaningful span
        return None
    return (best_start, best_start + best_len)


# ------------------------------------------------------------------
# MinHash baseline (GatewayB)
# ------------------------------------------------------------------

def run_minhash(prompts: list, tok_fn) -> list:
    from strategy_b.gateway_b import GatewayB
    from strategy_b.block_injector import build_injection_plan, coverage_fraction

    gw = GatewayB(
        tokenizer=tok_fn, jaccard_threshold=0.5,
        num_bands=20, rows_per_band=4, shingle_width=5, position_tolerance=0,
    )
    rows = []
    for idx, prompt in enumerate(prompts):
        r = gw.process(f"req_{idx}", prompt)
        has_aligned = r.has_injection and r.aligned_match is not None
        cov = 0.0
        if has_aligned:
            am = r.aligned_match
            plan = build_injection_plan(
                am, {i: i for i in range((len(am.donor_tokens)+15)//16)}
            )
            cov = coverage_fraction(plan)
        rows.append({
            "idx": idx, "method": "minhash",
            "js_hit": r.has_injection or (not r.has_injection and
                       gw.stats.js_hits > sum(1 for rr in rows if rr["js_hit"])),
            "aligned_hit": has_aligned,
            "coverage": cov,
            "span_start": r.aligned_match.span_start if has_aligned else -1,
        })
    return rows


def run_simhash(prompts: list, tok_fn, threshold: float = 0.80) -> list:
    matcher = SimHashMatcher(threshold=threshold)
    rows = []
    for idx, prompt in enumerate(prompts):
        token_ids = tok_fn(prompt)
        result = matcher.match(f"req_{idx}", token_ids)
        has_aligned = result is not None and result[2] is not None
        cov = 0.0
        if has_aligned:
            span = result[2]
            n_target = len(token_ids)
            # Coverage = aligned span tokens / total tokens
            cov = (span[1] - span[0]) / max(n_target, 1)
        rows.append({
            "idx": idx, "method": "simhash",
            "js_hit": result is not None,
            "aligned_hit": has_aligned,
            "coverage": cov,
            "span_start": result[2][0] if has_aligned else -1,
        })
    return rows


def summarize(rows: list, label: str) -> dict:
    n = len(rows)
    hits    = [r for r in rows if r["aligned_hit"]]
    covs    = [r["coverage"] for r in hits]
    starts  = [r["span_start"] for r in hits if r["span_start"] >= 0]
    return {
        "method": label,
        "total": n,
        "aligned_hits": len(hits),
        "aligned_hit_rate": len(hits) / max(n, 1),
        "mean_coverage": statistics.mean(covs) if covs else 0.0,
        "span_start_std": statistics.stdev(starts) if len(starts) > 1 else 0.0,
    }


def main():
    try:
        from transformers import AutoTokenizer  # type: ignore
        hf_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
        def tok_fn(s):
            return hf_tok(s, add_special_tokens=False)["input_ids"]
        print("Using Qwen2.5 tokenizer")
    except Exception:
        def tok_fn(s):
            return [hash(w) & 0xFFFF for w in s.split()]
        print("Warning: whitespace tokenizer")

    from benchmarks.templated_chat import generate_prompts  # type: ignore
    from benchmarks.multi_doc_summ import generate_multi_doc_workload  # type: ignore

    N = 300
    tc_prompts = list(generate_prompts(N, seed=0))
    md_items   = generate_multi_doc_workload(
        num_groups=20, docs_per_group=8,
        queries_per_group=15, docs_per_query=4, seed=42,
    )
    md_prompts = [x["prompt"] if isinstance(x, dict) else x for x in md_items[:N]]

    all_summary = []
    all_rows = []

    for wl_name, prompts in [("templated_chat", tc_prompts), ("multi_doc_summ", md_prompts)]:
        print(f"\n{'='*50}")
        print(f"Workload: {wl_name}  (n={len(prompts)})")
        print(f"{'='*50}")

        mh_rows = run_minhash(prompts, tok_fn)
        sh_rows = run_simhash(prompts, tok_fn, threshold=0.80)

        mh_sum = summarize(mh_rows, "MinHash/Jaccard")
        sh_sum = summarize(sh_rows, "SimHash/Cosine")

        for s in (mh_sum, sh_sum):
            s["workload"] = wl_name
            all_summary.append(s)
            print(f"\n  {s['method']}:")
            print(f"    Aligned hits:   {s['aligned_hits']}/{s['total']} "
                  f"({100*s['aligned_hit_rate']:.1f}%)")
            print(f"    Mean coverage:  {s['mean_coverage']:.1%}")
            print(f"    Span-start std: {s['span_start_std']:.1f} tokens")

        for r in mh_rows:
            r["workload"] = wl_name
            all_rows.append(r)
        for r in sh_rows:
            r["workload"] = wl_name
            all_rows.append(r)

    # Save
    hits_path = os.path.join(RESULTS_DIR, "minhash_vs_simhash_hits.csv")
    with open(hits_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        w.writeheader()
        w.writerows(all_rows)

    summary_path = os.path.join(RESULTS_DIR, "minhash_vs_simhash_summary.csv")
    fields = ["workload","method","total","aligned_hits","aligned_hit_rate",
              "mean_coverage","span_start_std"]
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in all_summary:
            w.writerow({k: s[k] for k in fields})

    print(f"\nSaved: {hits_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
