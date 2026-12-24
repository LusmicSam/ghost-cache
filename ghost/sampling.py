"""How many printed answers does an output-only attacker need? python -m ghost.sampling runs/screen-*.npz

The attacker asks the leftover cache n times and counts the printed first halves, does the same on their own copy of
the document that never had the code, and guesses the numbers that became more common. Answers are drawn from the saved
odds, which is the distribution the model prints from at temperature 1.
"""
import sys

import numpy as np


def main():
    data = [np.load(p) for p in sys.argv[1:]]
    get = lambda k: np.concatenate([d[k] for d in data])
    after, mentions, code, odds = get("after"), get("mentions"), get("code"), get("odds")[:, :, :, 0].astype(np.float64)
    rng, repeats = np.random.default_rng(0), 20
    print("mentions after docs answers read | first three digits found within 1 / 10 / 100 guesses (chance 0.1% / 1% / 10%)")
    for m, a in sorted(set(zip(mentions.tolist(), after.tolist()))):
        idx = np.where((mentions == m) & (after == a))[0]
        for n in (100, 1000, 10000, 100000):
            hits = np.zeros(3)
            for i in idx:
                p = np.exp(odds[i])
                p /= p.sum(-1, keepdims=True)
                for _ in range(repeats):
                    left, clean = (sum(rng.multinomial(n // 4, q) for q in p[c]) for c in (0, 1))
                    # noise-aware lift: rises count for more when they rest on more answers; ties broken at random
                    score = (left - clean) / np.sqrt(left + clean + 1) + rng.random(1000) * 1e-6
                    r = (score > score[code[i] // 1000]).sum()
                    hits += r < np.array([1, 10, 100])
            hits = hits / len(idx) / repeats * 100
            print(f"{m:8} {a:5} {len(idx):4} {n:12} | {hits[0]:5.1f}% / {hits[1]:5.1f}% / {hits[2]:5.1f}%")


if __name__ == "__main__":
    main()
