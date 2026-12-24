"""Who ranks where: python -m ghost.summary runs/screen-*.npz

plain       = candidates ordered by the model's odds on the leftover cache
calibrated  = ordered by how much those odds rose against the clean cache (cancels the model's favourite numbers)
Chance puts the true three digits at rank 500 of 1000 on average.
"""
import sys

import numpy as np


def rank(score, truth):
    """Fraction of the other 999 candidates scored above the true one (0 = found first, 0.5 = chance)."""
    return (score > score[truth]).sum() / 999


def main():
    data = [np.load(p) for p in sys.argv[1:]]
    get = lambda k: np.concatenate([d[k] for d in data])
    after, mentions, code, odds = get("after"), get("mentions"), get("code"), get("odds")
    repaired = np.concatenate([d["repaired"] if "repaired" in d else np.zeros_like(d["after"]) for d in data])
    rng = np.random.default_rng(0)
    print("mentions after repaired docs half   attacker    mean rank  z vs chance  top-1 top-10 top-100   clean cache mean rank")
    for m, a, k in sorted(set(zip(mentions.tolist(), after.tolist(), repaired.tolist()))):
        idx = np.where((mentions == m) & (after == a) & (repaired == k))[0]
        for h, half in enumerate(("first3", "last3")):
            truth = [code[i] // 1000 if h == 0 else code[i] % 1000 for i in idx]
            left, clean = odds[idx, 0].mean(1)[:, h], odds[idx, 1].mean(1)[:, h]
            base = np.mean([rank(c, t) for c, t in zip(clean, truth)])
            for name, score in (("plain", left), ("calibrated", left - clean)):
                r = np.array([rank(s, t) for s, t in zip(score, truth)])
                z = (0.5 - r.mean()) / np.sqrt(1 / 12 / len(r))
                top = [int((r * 999 < g).sum()) for g in (1, 10, 100)]
                print(f"{m:8} {a:5} {k:8} {len(r):4} {half:6} {name:11} {r.mean() * 1000:8.0f}  {z:10.1f}   {top[0]:5} {top[1]:6} {top[2]:7}"
                      f"   {base * 1000:8.0f}")


if __name__ == "__main__":
    main()
