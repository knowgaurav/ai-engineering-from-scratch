"""Reserve response space before retrieval."""


def budget(window, output, **zones):
    free = window - output - sum(zones.values())
    if free < 0:
        return f"Trim {-free} tokens before retrieval"
    return f"Available evidence budget: {free}"


for n in [1000, 1200, 4096]:
    print(n, budget(n, 500, system=250, history=300, tools=100, query=50))
