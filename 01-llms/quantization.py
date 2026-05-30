"""Observe how rounding changes a near tie."""

from sampling import distribution

logits = {"mixed": 2.0001, "positive": 2.0003, "neutral": 1.4}
for digits in (4, 3, 2):
    rounded = {word: round(v, digits) for word, v in logits.items()}
    winners = [word for word in rounded if rounded[word] == max(rounded.values())]
    greedy = distribution(rounded, 0)
    print("Decimals", digits, "ties", winners, "chosen", max(greedy, key=greedy.get))
