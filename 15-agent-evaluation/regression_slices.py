"""Locate prompt regressions by ticket category."""

from collections import Counter
from trace_eval import TICKETS, classify_v1, classify_v2

for classifier in [classify_v1, classify_v2]:
    mistakes = Counter()
    for ticket, text, priority, kind in TICKETS:
        predicted = classifier(text)
        if predicted != (priority, kind):
            mistakes[kind] += 1
            print(ticket, (priority, kind), "->", predicted)
    print(classifier.__name__, dict(mistakes))
