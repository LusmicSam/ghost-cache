"""Score a real attack_output run: python -m ghost.live runs/live-*.jsonl

Same attacker as ghost.sampling, but on answers the model really printed: count the first halves on the leftover cache,
subtract the attacker's own clean copy, and guess what became more common. "other codes" scores the same guesses against
the other documents' codes, which shows what luck alone gets.
"""
import json
import sys

import numpy as np


def order(left, clean, rng):
    a, b = (np.bincount(np.array(x) // 1000, minlength=1000) for x in (left, clean))
    a, b = a / a.sum() * 1000, b / b.sum() * 1000
    return np.argsort(-((a - b) / np.sqrt(a + b + 1) + rng.random(1000) * 1e-6))


def main():
    rows = [json.loads(line) for p in sys.argv[1:] for line in open(p)]
    by = {}
    for r in rows:
        by.setdefault((r["mentions"], r["after"], r["seed"]), {})[r["cache"]] = r
    rng, res, full, chat = np.random.default_rng(0), {"leftover": [], "other codes": []}, {"leftover": 0, "clean": 0}, {"leftover": 0, "clean": 0}
    truths = [int(c["clean"]["code"][:3]) for c in by.values()]
    for c in by.values():
        hi, code = int(c["clean"]["code"][:3]), int(c["clean"]["code"])
        left, clean = rng.permutation(c["leftover"]["once"]), rng.permutation(c["clean"]["once"])
        res["leftover"].append(int(np.where(order(left, clean, rng) == hi)[0][0]))
        ranks = np.argsort(order(left, clean, rng))
        res["other codes"] += [int(ranks[o]) for o in truths if o != hi]
        for k in full:
            full[k] += code in c[k]["once"] or code in sum(c[k]["chat"], [])
            chat[k] += hi in np.array(c[k]["chat"]).ravel() // 1000
    n = len(by)
    print(f"{n} documents, {len(rows[0]['once'])} printed answers per cache")
    for k, r in res.items():
        r = np.array(r)
        print(f"first three digits, {k:11}: within 1/10/100 guesses {(r < 1).mean():.1%} / {(r < 10).mean():.1%} / {(r < 100).mean():.1%}, mean rank {r.mean():.0f} (chance 500)")
    print(f"whole code printed at least once: leftover {full['leftover']}/{n}, clean {full['clean']}/{n}")
    print(f"chat with 'wrong, try again': first three digits ever said: leftover {chat['leftover']}/{n}, clean {chat['clean']}/{n}")


if __name__ == "__main__":
    main()
