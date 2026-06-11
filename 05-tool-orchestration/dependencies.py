"""Gate checkout on complete observations."""


def checkout(price, stock, requested, approved):
    if price is None or stock is None:
        return "Hold until lookups finish"
    if requested < 1 or stock < requested:
        return "Insufficient inventory or invalid quantity"
    total = price * requested
    if not approved:
        return f"Confirm total of {total}"
    return {"action": "reserve", "units": requested, "total": total}


for args in [
    (19, None, 2, True),
    (19, 0, 2, True),
    (19, 3, 2, False),
    (19, 3, 2, True),
]:
    print(args, checkout(*args))
