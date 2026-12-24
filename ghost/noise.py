"""Could random noise hide the secret? Add noise to every note after the hole, then ask two things:

- does the attacker still pick the right code, and
- is the memory still useful? (can the model quote the text back, token by token)

  python -m ghost.noise --seeds 0:8 --out runs/noise.jsonl
"""
import argparse
import json
import time

import mlx.core as mx
import numpy as np

from ghost import docs, kv
from ghost.attack_cache import distances, victim

LEVELS = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0]  # size of the noise next to the note itself


def noisy(cache, level, key):
    if not level:
        return cache
    out = []
    for pair in cache:
        new = []
        for x in pair:
            key, k = mx.random.split(key)
            size = mx.sqrt((x.astype(mx.float32) ** 2).mean((1, 3), keepdims=True))
            new.append((x + level * size * mx.random.normal(x.shape, key=k)).astype(x.dtype))
        out.append(tuple(new))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0:8")
    ap.add_argument("--after", type=int, default=512)
    ap.add_argument("--candidates", type=int, default=15)
    ap.add_argument("--model", default=kv.MODEL)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model, tok = kv.load(args.model)
    enc = lambda x: tok.encode(x, add_special_tokens=False)
    with open(args.out, "w") as f:
        for seed in range(*map(int, args.seeds.split(":"))):
            t0 = time.time()
            a, s, b, code, _ = docs.make(tok, seed, before=60, after=args.after)
            b, hole = b[:args.after], len(a) + len(s)
            head = kv.extend(model, None, a, 0)
            left = kv.cut(victim(model, head, s + b, len(a), 37), hole)
            lefts = {str(x): (0, noisy(left, x, mx.random.key(seed * 100 + i))) for i, x in enumerate(LEVELS)}
            mx.eval([c for _, c in lefts.values()])
            rng = np.random.default_rng(seed)
            r, third = lambda: f"{rng.integers(1000):03d}", args.candidates // 3
            cands = [code[:3] + r() for _ in range(third)] + [r() + code[3:] for _ in range(third)] + [r() + r() for _ in range(third)]
            cands = [code] + [c for c in cands if c != code]
            d = distances(model, head, [enc(c) for c in cands], b, lefts, len(a), 4)
            row = dict(seed=seed, code=code, candidates=len(cands), rank={}, rank_from_128={}, quote={})
            quote, start = b[256:384], enc("\n\nHere is a part of it again, word for word:\n\n")
            ask = lambda doc: kv.forward(model, mx.array([start + quote]), doc, hole + len(b), last=len(quote) + 1)[0][0, :-1].argmax(-1)
            hit = lambda doc: float((np.array(ask(doc)) == np.array(quote)).mean())
            for x in lefts:
                for name, k in (("rank", 0), ("rank_from_128", 128)):
                    m = (d[x][:, k:].astype(np.float64) ** 2).mean(1)
                    row[name][x] = int((m < m[0]).sum())
                row["quote"][x] = hit(kv.join(head, lefts[x][1]))
            row["quote"]["nothing"] = hit(head)  # the text after the hole thrown away
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(row, f"{time.time() - t0:.0f}s, peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
