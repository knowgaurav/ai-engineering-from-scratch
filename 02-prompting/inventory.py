"""Track state changes and grade the final set."""

from prompt_trials import canonical

items = {"apple", "banana", "carrot"}
for old, new in [
    ("apple", "date"),
    ("carrot", "apple"),
    ("banana", "eggplant"),
    ("date", None),
]:
    items.remove(old)
    if new:
        items.add(new)
    print(sorted(items))
gold = canonical(",".join(items), "box")
for response in ["eggplant, apple", "apple,eggplant,date", "apple,apple"]:
    print(response, canonical(response, "box") == gold)
