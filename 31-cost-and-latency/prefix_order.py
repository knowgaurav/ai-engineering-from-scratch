"""Measure how prefix placement affects reuse."""

from cost import shared_prefix_tokens

prefix = "Return a billing summary with taxes discounts and amount due"
requests = ["invoice A", "invoice B", "invoice C"]
for stable_first in [True, False]:
    prompts = [f"{prefix} {r}" if stable_first else f"{r} {prefix}" for r in requests]
    hits = [shared_prefix_tokens(a, b) for a, b in zip(prompts, prompts[1:])]
    print("Stable first", stable_first, "common leading words", hits)
