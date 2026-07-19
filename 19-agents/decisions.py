"""Choose a workflow or an observation loop."""

from agent_loop import search_codebase


def plan(query):
    if query.startswith("list:"):
        return "fixed lookup", [query[5:]]
    return "adaptive search", [
        query,
        query.lower().replace(" ", "_"),
        query.upper().replace(" ", "_"),
    ]


for q in ["list:PLAN_LIMIT", "plan limit", "unknown capability"]:
    mode, terms = plan(q)
    for term in dict.fromkeys(terms):
        hits = search_codebase(term)
        print(mode, term, hits)
        if hits:
            break
    else:
        print("Ask for a symbol or path")
