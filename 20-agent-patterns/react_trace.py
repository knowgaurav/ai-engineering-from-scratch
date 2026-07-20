"""Alternate a product lookup with calculation."""

prices = {"monitor": 180, "keyboard": 60}


def react(cart):
    observed = {}
    for product in cart:
        print("lookup", product)
        observed[product] = prices.get(product)
        if observed[product] is None:
            return "Ask purchasing for the missing price"
    print("observations", observed)
    return sum(observed[key] * qty for key, qty in cart.items())


for cart in [{"monitor": 2, "keyboard": 1}, {"stand": 1}]:
    print(react(cart))
