"""
Templated-chat workload generator for Strategy B benchmarks.
Only the generate_prompts function is needed here; the full benchmark suite
(APC/SemShareKV evaluation) lives in the original jaccardserve/benchmarks/.
"""

from __future__ import annotations

import random

NAMES = [
    "Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Heidi",
    "Ivan", "Judy", "Kevin", "Linda", "Mallory", "Niaj", "Olivia", "Peggy",
    "Quentin", "Rupert", "Sybil", "Trent", "Uma", "Victor", "Wendy", "Xavier",
    "Yvonne", "Zara",
]
ROLES = [
    "software engineer", "data scientist", "product manager",
    "research analyst", "trader", "physician", "lawyer", "designer",
]
ORGS = [
    "Meta", "Google", "Anthropic", "OpenAI", "Microsoft", "Apple",
    "Stripe", "Citadel", "JPMorgan", "Goldman Sachs",
]
TEMPLATES = [
    (
        "You are an assistant for {name}, who works as a {role} at {org}. "
        "Help them with their request. Be concise and accurate. Always cite "
        "sources when you reference factual claims. If you do not know the "
        "answer, say so rather than guessing."
    ),
    (
        "Acting on behalf of {name}, a {role} based at {org}, respond to the "
        "following user query. Maintain a professional tone. Decompose the "
        "problem before answering. If clarification is needed, ask."
    ),
]
USER_TURNS = [
    "Summarize the attached document.",
    "What is the capital of France?",
    "Write a SQL query to find the top ten customers by revenue.",
    "Explain locality sensitive hashing in two paragraphs.",
    "Draft a polite email declining a meeting.",
]


def generate_prompts(n: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        template = rng.choice(TEMPLATES)
        system = template.format(
            name=rng.choice(NAMES),
            role=rng.choice(ROLES),
            org=rng.choice(ORGS),
        )
        user = rng.choice(USER_TURNS)
        out.append(system + "\n\nUser: " + user)
    return out
