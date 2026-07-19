"""A scripted proposal and a separate deterministic verifier."""

PRICES = {"monitor": 180, "keyboard": 50}
REQUEST = {"monitor": 2, "keyboard": 1}


def propose(feedback):
    draft = {name: 1 for name in REQUEST}
    draft.update(feedback)
    return draft


def check(draft):
    return {name: qty for name, qty in REQUEST.items() if draft.get(name) != qty}


def run(max_rounds):
    feedback = {}
    for turn in range(max_rounds):
        draft = propose(feedback)
        print("Proposal", turn + 1, draft)
        errors = check(draft)
        if not errors and draft.keys() == REQUEST.keys():
            return sum(PRICES[name] * qty for name, qty in draft.items())
        feedback.update(errors)
        print("Correct these quantities:", errors)
    return "Needs review"


if __name__ == "__main__":
    print("Verified total:", run(2))
