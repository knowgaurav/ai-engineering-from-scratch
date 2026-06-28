"""Route definitions and impact questions differently."""

from graph_lookup import build_code_graph, traverse, format_path

edges, snippets = build_code_graph()


def lookup(symbol, mode):
    if symbol not in snippets:
        return ["Unknown symbol"]
    if mode == "definition":
        return snippets[symbol].splitlines()[:3]
    parents = {}
    for caller, links in edges.items():
        for relation, target in links:
            if relation == "CALLS":
                parents.setdefault(target, []).append(("called by", caller))
    return [format_path(p) for p in traverse(parents, symbol, 2, {"called by"})]


for mode in ["definition", "impact"]:
    print(mode, *lookup("BillingService.is_within_quota", mode), sep="\n")
