"""Attack 2: recover the deleted code from the leftover cache itself.

The attacker has the leftover cache, the same public model and the text around the hole. For a guessed code they rerun
the text and compare the states of the tokens after it with the leftovers; the right guess reproduces them.

  python -m ghost.attack_cache crack  --seeds 0:5            # all 10^6 codes, one half at a time, from 1 leftover token
  python -m ghost.attack_cache repair --seeds 0:3 --bits 4   # how far after the code does it still show?
"""
import argparse
import json
import time

import mlx.core as mx
import numpy as np

from ghost import docs, kv


def quantize(cache, bits):
    """Store the cache the way servers do to save memory (group-wise 4/8-bit), then read it back."""
    if not bits:
        return cache
    f = lambda x: mx.dequantize(*mx.quantize(x.astype(mx.float32), group_size=64, bits=bits), group_size=64, bits=bits)
    return [(f(k), f(v)) for k, v in cache]


def distances(model, head, secrets, after, lefts, pos, batch):
    """Relative distance {name: [candidate, token]} between each candidate's states after the code and each leftover.

    lefts is {name: (bits, cache)}. The attacker stores their own copy the way the victim did, so storage error cancels.
    """
    out = {name: [] for name in lefts}
    for i in range(0, len(secrets), batch):
        t = mx.array([s + after for s in secrets[i:i + batch]])
        _, new = kv.forward(model, t, head, pos)
        new = [(k[:, :, -len(after):], v[:, :, -len(after):]) for k, v in new]
        for name, (bits, left) in lefts.items():
            total = 0
            for mine, theirs in zip(quantize(new, bits), left):
                for x, y in zip(mine, theirs):
                    x, y = x.astype(mx.float32), y.astype(mx.float32)
                    total = total + ((x - y) ** 2).sum((1, 3)) / (y ** 2).sum((1, 3))
            d = mx.sqrt(total / (2 * len(new)))
            mx.eval(d)
            out[name].append(np.array(d))
    return {name: np.concatenate(d) for name, d in out.items()}


def victim(model, head, tokens, pos, chunk):
    """The victim's own prefill, in chunks. Different chunking rounds differently, as another machine would."""
    cache = head
    for i in range(0, len(tokens), chunk):
        cache = kv.extend(model, cache, tokens[i:i + chunk], pos + i)
    return cache


def crack(model, tok, seed, args):
    """Search all 10^6 codes: rank the first halves, then try every second half under each until one clearly fits.

    A right guess fits several times better than any other, so the attacker knows when to stop without asking anyone.
    With --skip k the first k tokens after the code were recomputed, and the attack uses the one after them.
    """
    a, s, b, code, item = docs.make(tok, seed, before=args.before, after=args.skip)
    b = b[:args.skip + 1]
    head = kv.extend(model, None, a, 0)
    if args.clean:  # control: these notes never saw a code, so the search should find nothing
        left = kv.cut(victim(model, head, b, len(a) + len(s), args.chunk), len(a))
    else:
        left = kv.cut(victim(model, head, s + b, len(a), args.chunk), len(a) + len(s))
    lefts = {"x": (args.bits, quantize(left, args.bits))}
    three = [tok.encode(f"{i:03d}", add_special_tokens=False) for i in range(1000)]
    run = lambda pairs: distances(model, head, [three[h] + three[l] for h, l in pairs], b, lefts, len(a),
                                  max(2, 150 // (len(b) + len(s))))["x"][:, args.skip]
    # The second half is still unknown, so score each first half with a few different ones and average.
    fillers = np.linspace(0, 999, args.fillers + 1, dtype=int)[:-1]
    first = np.mean([run([(h, int(x)) for h in range(1000)]) for x in fillers], axis=0)
    hi, tried = int(code[:3]), 1000 * len(fillers)
    for h in np.argsort(first)[:args.keep]:
        d = run([(int(h), l) for l in range(1000)])
        tried, (best, second) = tried + 1000, np.sort(d)[:2]
        if best < 0.6 * second:
            break
    guess = f"{h:03d}{d.argmin():03d}" if best < 0.6 * second else None
    return dict(clean=args.clean, fillers=args.fillers, seed=seed, code=code, guess=guess, right=guess == code, skip=args.skip, bits=args.bits, tried=tried,
                first3_rank=int((first < first[hi]).sum()), best=float(best), runner_up=float(second))


def repair(model, tok, seed, args):
    a, s, b, code, item = docs.make(tok, seed, before=args.before, after=args.after)
    b = b[:args.after]
    head = kv.extend(model, None, a, 0)
    left = kv.cut(victim(model, head, s + b, len(a), args.chunk), len(a) + len(s))
    clean = kv.cut(victim(model, head, b, len(a) + len(s), args.chunk), len(a))  # control: never saw the code
    lefts = {"exact": (0, left), "8bit": (8, quantize(left, 8)), "4bit": (4, quantize(left, 4)), "clean": (0, clean)}
    rng = np.random.default_rng(seed)
    r = lambda: f"{rng.integers(1000):03d}"
    third = args.candidates // 3  # near misses (one half right) are the hard decoys
    cands = [code[:3] + r() for _ in range(third)] + [r() + code[3:] for _ in range(third)] + [r() + r() for _ in range(third)]
    cands = [code] + [c for c in cands if c != code]
    secrets = [tok.encode(c, add_special_tokens=False) for c in cands]
    dist = distances(model, head, secrets, b, lefts, len(a), args.batch)
    row = dict(seed=seed, code=code, candidates=len(cands), tokens=len(b), chunk=args.chunk, rank={}, margin={}, true={}, nearest={})
    for name, d in dist.items():
        # After repairing k tokens the attacker only has the states from token k on.
        tail = {k: np.sqrt((d[:, k:] ** 2).mean(1)) for k in args.repaired if k < len(b)}
        row["rank"][name] = {k: int((t < t[0]).sum()) for k, t in tail.items()}
        row["margin"][name] = {k: round(float(t[1:].min() / t[0]), 3) for k, t in tail.items()}
        row["true"][name], row["nearest"][name] = d[0].tolist(), d[1:].min(0).tolist()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["crack", "repair"])
    ap.add_argument("--seeds", default="0:3")
    ap.add_argument("--before", type=int, default=60)
    ap.add_argument("--after", type=int, default=512)
    ap.add_argument("--bits", type=int, default=0)
    ap.add_argument("--keep", type=int, default=20, help="crack: first halves to try before giving up")
    ap.add_argument("--fillers", type=int, default=1, help="crack: second halves to average over when ranking first halves")
    ap.add_argument("--clean", action="store_true", help="crack: attack a cache that never saw the code")
    ap.add_argument("--skip", type=int, default=0, help="crack: tokens after the code that were recomputed")
    ap.add_argument("--candidates", type=int, default=15)
    ap.add_argument("--repaired", type=int, nargs="+", default=[0, 8, 32, 128, 384])
    ap.add_argument("--chunk", type=int, default=37)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--model", default=kv.MODEL)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model, tok = kv.load(args.model)
    with open(args.out, "w") as f:
        for seed in range(*map(int, args.seeds.split(":"))):
            t0 = time.time()
            row = (crack if args.mode == "crack" else repair)(model, tok, seed, args)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print({k: v for k, v in row.items() if k not in ("true", "nearest")}, f"{time.time() - t0:.0f}s", flush=True)
    print(f"peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
