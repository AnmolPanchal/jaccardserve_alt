"""
Multi-document summarization workload generator for Strategy B benchmarks.
Only the generate_multi_doc_workload function is needed here; the full
benchmark suite lives in the original jaccardserve/benchmarks/.
"""

from __future__ import annotations

import random

DOC_VOCAB = [
    "earnings", "revenue", "growth", "decline", "merger", "acquisition",
    "regulator", "compliance", "court", "ruling", "appeal", "injunction",
    "market", "share", "competitor", "valuation", "billion", "million",
    "quarter", "fiscal", "investor", "analyst", "outlook", "guidance",
    "technology", "platform", "infrastructure", "deployment", "scalability",
    "patient", "treatment", "trial", "efficacy", "regulatory", "approval",
    "policy", "legislation", "framework", "proposal", "committee", "hearing",
    "researchers", "study", "data", "findings", "methodology", "conclusion",
    "supply", "chain", "logistics", "shortage", "demand", "production",
    "agreement", "partnership", "joint", "venture", "stake", "shareholder",
]

TEMPLATES = [
    "Summarize the following documents in three sentences:\n\n{docs}\n\nFocus on key findings.",
    "Given these source documents:\n\n{docs}\n\nProvide a concise summary highlighting the main themes.",
    "Read the documents below and produce a structured summary:\n\n{docs}",
    "The following articles cover related topics:\n\n{docs}\n\nWrite a unified summary.",
]


def generate_document(seed: int, length: int = 60) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(DOC_VOCAB) for _ in range(length))


def generate_multi_doc_workload(
    num_groups: int,
    docs_per_group: int,
    queries_per_group: int,
    docs_per_query: int,
    seed: int = 0,
) -> list[dict]:
    """Generate the workload. Returns list of dicts with prompt + metadata."""
    rng = random.Random(seed)
    out = []
    docs_by_group: dict[int, list[str]] = {}
    for g in range(num_groups):
        docs_by_group[g] = [
            generate_document(seed=g * 100 + i) for i in range(docs_per_group)
        ]

    for g in range(num_groups):
        docs = docs_by_group[g]
        for q in range(queries_per_group):
            template = rng.choice(TEMPLATES)
            chosen_ids = sorted(rng.sample(range(docs_per_group), docs_per_query))
            order = chosen_ids[:]
            rng.shuffle(order)
            if rng.random() < 0.3 and q > 0:
                swap_in_candidates = [
                    i for i in range(docs_per_group) if i not in chosen_ids
                ]
                if swap_in_candidates:
                    order[0] = rng.choice(swap_in_candidates)
            doc_text = "\n\n".join(f"[doc {i}] {docs[i]}" for i in order)
            prompt = template.format(docs=doc_text)
            out.append({
                "prompt": prompt,
                "group_id": g,
                "is_outlier": False,
                "doc_ids": tuple(order),
            })

    for g in range(num_groups):
        other_g = (g + num_groups // 2) % num_groups
        docs = docs_by_group[other_g]
        chosen_ids = sorted(rng.sample(range(docs_per_group), docs_per_query))
        template = rng.choice(TEMPLATES)
        doc_text = "\n\n".join(f"[doc {i}] {docs[i]}" for i in chosen_ids)
        prompt = template.format(docs=doc_text)
        out.append({
            "prompt": prompt,
            "group_id": g,
            "is_outlier": True,
            "doc_ids": tuple(chosen_ids),
        })

    return out
