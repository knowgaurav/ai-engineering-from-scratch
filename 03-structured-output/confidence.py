"""Compare stated confidence with empirical accuracy."""

from statistics import mean

# Each entry is a correctness label at the stated confidence.
bins = {0.6: [1, 0, 1, 0, 1], 0.8: [1, 0, 1, 1, 1], 0.95: [1, 0, 0, 1, 1]}
error = 0
for claimed, labels in bins.items():
    observed = mean(labels)
    print(claimed, "observed", observed, "gap", round(claimed - observed, 3))
    error += abs(claimed - observed) * len(labels)
print("Expected calibration error", round(error / sum(map(len, bins.values())), 3))
