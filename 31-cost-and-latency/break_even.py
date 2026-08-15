"""Find the cache hit rate that pays for writes."""

from cost import portfolio_cache_cost

for n in (2, 5, 10, 100):
    for hits in range(n):
        normal, cached = portfolio_cache_cost(n, hits)
        if cached < normal:
            print(n, "minimum hits", hits, "savings USD", normal - cached)
            break
    else:
        print(n, "no saving")
