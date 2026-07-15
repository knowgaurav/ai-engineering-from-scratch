"""Update a structured summary before eviction."""

from migration_recall import STEPS, structured_summary, REQUIRED

recent = []
summary = []
for i, turn in enumerate(STEPS, 1):
    recent.append(turn)
    if len(recent) > 3:
        summary = list(dict.fromkeys(summary + structured_summary(recent[:2])))
        del recent[:2]
    prompt = " ".join(summary + recent)
    print(
        i,
        "raw turns",
        len(recent),
        "summary fields",
        len(summary),
        "retained",
        sum(x in prompt for x in REQUIRED),
    )
