"""How far does the deleted code still tilt the model's answers? (odds only, no sampling: cheap enough for many documents)

  python -m ghost.screen --seeds 0:20 --after 0 400 --mentions 0 1

Every guess in attack_output is a draw from these odds, so a code no likelier here than on the clean cache cannot be
won by asking more often.
"""
import argparse
import time

import mlx.core as mx
import numpy as np

from ghost import docs, kv
from ghost.attack_output import Attacker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0:20")
    ap.add_argument("--after", type=int, nargs="+", default=[0, 400])
    ap.add_argument("--mentions", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--before", type=int, default=150)
    ap.add_argument("--model", default=kv.MODEL)
    ap.add_argument("--repaired", type=int, nargs="+", default=[0], help="tokens recomputed after the hole")
    ap.add_argument("--full", action="store_true", help="also score the cache with the code still in it")
    ap.add_argument("--out", required=True, help=".npz")
    args = ap.parse_args()
    model, tok = kv.load(args.model)
    atk, t0, rows = Attacker(model, tok, 0), time.time(), []
    for seed in range(*map(int, args.seeds.split(":"))):
        for after in args.after:
            for m in args.mentions:
                a, s, b, code, item = docs.make(tok, seed, before=args.before, after=after, mentions=bool(m))
                case = kv.Case(model, a, s, b)
                clean = [atk.odds(c, case.pos, item, code) for c in [case.clean] + ([case.full] if args.full else [])]
                for k in args.repaired:
                    rows.append((seed, after, m, k, int(code), np.stack([atk.odds(case.leftover(k), case.pos, item, code)] + clean)))
        print(seed, f"{time.time() - t0:.0f}s", flush=True)
        seeds, afters, ms, ks, codes, odds = zip(*rows)  # saved after every document, so a killed run keeps its work
        np.savez(args.out, seed=seeds, after=afters, mentions=ms, repaired=ks, code=codes, odds=np.stack(odds).astype(np.float32))


if __name__ == "__main__":
    main()
