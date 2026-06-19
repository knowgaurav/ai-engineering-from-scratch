"""Estimate HNSW layers and memory overhead."""

from nearest import sample_hnsw_layers

count = 10000
for m in (8, 16, 32):
    layers = sample_hnsw_layers(count, m)
    # Approximate full adjacency lists, base layer 2M, upper layers M.
    links = 4 * m * (sum(layers.values()) + count)
    for dims in (384, 1536):
        payload = count * dims * 4
        print(
            m,
            dims,
            "top layer",
            max(layers),
            "vectors MiB",
            round(payload / 2**20, 2),
            "link budget MiB",
            round(links / 2**20, 2),
        )
