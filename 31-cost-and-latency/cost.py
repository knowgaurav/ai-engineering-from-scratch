"""Token economics, provider prefix (KV) caching, Batch API, budgets and streaming.

All prices are illustrative USD rates per million tokens.
"""

from decimal import Decimal

FRESH_INPUT = Decimal("2.00")
CACHE_WRITE = Decimal("2.50")  # Explicit cache-creation surcharge (e.g. Anthropic cache_control).
CACHED_READ = Decimal("0.50")
OUTPUT = Decimal("8.00")


def request_cost(total_input, cached_input, output, cache_write_tokens=0, cached_rate=CACHED_READ):
    if not 0 <= cached_input <= total_input or cache_write_tokens < 0 or output < 0:
        raise ValueError("Invalid token counts")
    fresh = total_input - cached_input - cache_write_tokens
    if fresh < 0:
        raise ValueError("Cached + write tokens exceed total input")
    return (
        fresh * FRESH_INPUT
        + cache_write_tokens * CACHE_WRITE
        + cached_input * cached_rate
        + output * OUTPUT
    ) / Decimal(1_000_000)


class TokenBudget:
    """Check the USD budget before authorizing another call."""

    def __init__(self, max_usd: Decimal):
        self.max_usd = max_usd
        self.spent = Decimal("0")

    def charge(self, amount: Decimal) -> bool:
        if self.spent + amount > self.max_usd:
            return False
        self.spent += amount
        return True


def shared_prefix_tokens(prompt_a, prompt_b):
    """Exact token-level prefix match (simplified to whitespace words) models KV reuse."""
    words_a, words_b = prompt_a.split(), prompt_b.split()
    matched = 0
    for left, right in zip(words_a, words_b):
        if left != right:
            break
        matched += 1
    return matched


def simulate_prefix_reuse(prompts, min_prefix_words=8):
    """Show why dynamic fields or a one-word early edit invalidate the entire prefix."""
    cached_prompt = None
    results = []
    for idx, prompt in enumerate(prompts, 1):
        words = prompt.split()
        hit = shared_prefix_tokens(cached_prompt, prompt) if cached_prompt else 0
        if hit < min_prefix_words:
            cached_prompt = prompt
            status = f"MISS (cache write; only {hit} shared leading words)"
        else:
            status = f"HIT ({hit}/{len(words)} prefix words reused)"
        results.append((idx, status))
    return results


def timing(events):
    start, *tokens = events
    return {"ttft_ms": tokens[0] - start, "total_ms": tokens[-1] - start}


def portfolio_cache_cost(requests=10, hits=9):
    """Illustrative rates in USD per million inputs. Excludes output."""
    if requests < 1 or not 0 <= hits < requests:
        raise ValueError("A cold run requires at least one write")
    stable, dynamic = 100_000, 1_000
    normal, write, read = map(Decimal, ("3.00", "3.75", "0.30"))
    uncached = requests * (stable + dynamic) * normal
    prefix = stable * ((requests - hits) * write + hits * read)
    return uncached / 1_000_000, (prefix + requests * dynamic * normal) / 1_000_000


if __name__ == "__main__":
    for hits in (0, 9):
        plain, cached = portfolio_cache_cost(hits=hits)
        print(f"{hits}/10 hits, input only: plain ${plain:.3f}, cached ${cached:.3f}")

    # 1) Illustrative single-request, explicit vs implicit prefix cache, and Batch API comparison.
    uncached = request_cost(10_000, cached_input=0, output=500)
    explicit_hit = request_cost(10_000, cached_input=8_000, output=500, cached_rate=CACHED_READ)
    implicit_hit = request_cost(10_000, cached_input=8_000, output=500, cached_rate=FRESH_INPUT * Decimal("0.5"))
    batch_uncached = uncached * Decimal("0.5")  # Batch APIs typically cut cost by ~50%.
    print(
        f"Illustrative per-request: uncached=${uncached:.4f}, explicit_cache=${explicit_hit:.4f}, "
        f"implicit_50pct=${implicit_hit:.4f}, batch=${batch_uncached:.4f}"
    )

    # 2) Enforce the budget before each call.
    budget = TokenBudget(max_usd=Decimal("0.04"))
    accepted = [budget.charge(uncached) for _ in range(3)]
    print(f"TokenBudget ($0.04 cap at ${uncached:.4f}/call): accepted={accepted}, spent=${budget.spent:.4f}")

    # 3) Hourly token volume (50k prompt x 100 req/hr, 10% miss rate).
    hourly_uncached = 50_000 * 100
    hourly_full_price_with_cache = int(hourly_uncached * 0.10)
    print(
        f"Hourly example: {hourly_uncached:,} -> {hourly_full_price_with_cache:,} full-price input tokens/hr (~90% drop)"
    )

    # 4) Compare stable and changing prompt prefixes.
    stable = "Role: Principal DB Architect with 25 years experience. Rules: cite indexes and explain plans."
    bad_order = [
        f"Request ID: A {stable} Question: Explain B-Tree.",
        f"Request ID: B {stable} Question: Explain MVCC.",
    ]
    good_order = [
        f"{stable} Question: Explain B-Tree. Request ID: A",
        f"{stable} Question: Explain MVCC. Request ID: B",
        "Role: Senior DB Architect with 20 years experience. Rules: cite indexes and explain plans. Question: Explain WAL.",
    ]
    print("Dynamic request ID at START (breaks KV cache):", simulate_prefix_reuse(bad_order))
    print("Dynamic fields at END, then 1-word edit at top:", simulate_prefix_reuse(good_order))

    # 5) Compare time to first token with end-to-end latency.
    print("Streaming TTFT vs total:", timing([0, 240, 390, 650, 1000]))
