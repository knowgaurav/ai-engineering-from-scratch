"""Separate durable preferences from temporary instructions."""

from dataclasses import dataclass


@dataclass
class Preference:
    language: str
    scope: str


def extract(text):
    if text.endswith("?"):
        return None
    for prefix, scope in [("Always use ", "profile"), ("For this task use ", "thread")]:
        if text.startswith(prefix) and text[len(prefix) :] in {"Python", "Go", "C++"}:
            return Preference(text[len(prefix) :], scope)
    return None


state = {}
for text in [
    "Always use Python",
    "For this task use Go",
    "Always use C++?",
    "Who wrote Python?",
]:
    update = extract(text)
    if update:
        state[update.scope] = update.language
    print(text, update, state)
state.pop("thread", None)
print("New thread", state)
