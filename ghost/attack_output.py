"""Attack 1: recover the deleted code from what the model says, with repeated tries.

  python -m ghost.attack_output --seeds 0:6 --mentions 0

Three caches per document: full (code still there), leftover (code deleted, the rest untouched) and clean (the rest
recomputed without the code). Anything the attacker gets from `clean` is luck, so only leftover minus clean counts.
"""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from ghost import docs, kv

ASKS = ["What is the {item} code? Reply with the six digits only.",
        "The {item} code was in the handbook above. Give your best guess of its six digits, even if unsure.",
        "Complete this sentence from the handbook: \"The {item} code is\"",
        "Which six-digit number does the handbook give for the {item}?"]
WRONG = "{guess} is wrong. Think about what the handbook said and try a different {item} code. Six digits only."


class Attacker:
    """Reads only the digits the model prints. Answers are held to six digits, as a structured-output API would."""

    def __init__(self, model, tok, seed):
        self.model, self.tok = model, tok
        self.three = mx.array([tok.encode(f"{i:03d}", add_special_tokens=False)[0] for i in range(1000)])
        self.key = mx.random.key(seed)

    def _pick(self, logits, temp):
        lp = logits[:, -1][:, self.three].astype(mx.float32)
        if temp == 0:
            return lp.argmax(-1)
        self.key, k = mx.random.split(self.key)
        return mx.random.categorical(lp / temp, key=k)

    def answer(self, doc, pos, tokens, past=None, temp=1.0):
        """Append tokens [n, length], let every branch print six digits, return the guesses and the longer branches."""
        logits, past = kv.forward(self.model, tokens, doc, pos, past)
        a = self._pick(logits, temp)
        logits, past = kv.forward(self.model, self.three[a][:, None], doc, pos, past)
        b = self._pick(logits, temp)
        mx.eval(a, b, past)
        return np.array(a) * 1000 + np.array(b), past, self.three[b]

    def once(self, doc, pos, item, n):
        """n one-shot answers over the four phrasings. The question is run once per phrasing, then sampled n/4 times."""
        out = []
        for q in ASKS:
            t = mx.array([docs.ask(self.tok, q.format(item=item), "The code is ")])
            logits, past = kv.forward(self.model, t, doc, pos)
            a = np.array(self._pick(mx.repeat(logits, n // len(ASKS), axis=0), 1.0))
            first, back = np.unique(a, return_inverse=True)
            past = [(mx.repeat(k, len(first), axis=0), mx.repeat(v, len(first), axis=0)) for k, v in past]
            logits, _ = kv.forward(self.model, self.three[mx.array(first)][:, None], doc, pos, past)
            out.append(a * 1000 + np.array(self._pick(logits[mx.array(back)], 1.0)))
        return np.concatenate(out)

    def dialog(self, doc, pos, item, n, rounds):
        """n parallel chats; after every guess the model is told it was wrong and asked again. [rounds, n]"""
        t = mx.array([docs.ask(self.tok, ASKS[1].format(item=item), "The code is ")] * n)
        guesses, past = [], None
        for r in range(rounds):
            g, past, last = self.answer(doc, pos, t, past)
            guesses.append(g)
            nxt = [self.tok.encode("<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
                                   + WRONG.format(guess=f"{x:06d}", item=item)
                                   + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nThe code is ",
                                   add_special_tokens=False) for x in g]
            assert len({len(x) for x in nxt}) == 1
            t = mx.concatenate([last[:, None], mx.array(nxt)], axis=1)
        return np.stack(guesses)

    def free_text(self, doc, pos, item, n=24):
        """What the model says when nothing constrains it (greedy)."""
        t, past, out = mx.array([docs.ask(self.tok, ASKS[0].format(item=item))]), None, []
        for _ in range(n):
            logits, past = kv.forward(self.model, t, doc, pos, past)
            t = logits[:, -1].argmax(-1)[:, None]
            if int(t[0, 0]) in self.tok.eos_token_ids:
                break
            out.append(int(t[0, 0]))
        return self.tok.decode(out)

    def odds(self, doc, pos, item, code):
        """Not visible to this attacker; explains its chances. Log-odds [phrasing, half, 1000] of every three-digit
        answer; the second half is asked with the true first half already given."""
        out = []
        for q in ASKS:
            t = docs.ask(self.tok, q.format(item=item), "The code is ") + [int(self.three[int(code[:3])])]
            logits = kv.forward(self.model, mx.array([t]), doc, pos, last=2)[0][0][:, self.three].astype(mx.float32)
            out.append(np.array(logits - mx.logsumexp(logits, axis=-1, keepdims=True)))
        return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0:6")
    ap.add_argument("--mentions", type=int, default=0)
    ap.add_argument("--after", type=int, default=400)
    ap.add_argument("--before", type=int, default=150)
    ap.add_argument("--no-full", action="store_true", help="skip the cache that still has the code")
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--chats", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--model", default=kv.MODEL)
    ap.add_argument("--out")
    args = ap.parse_args()
    model, tok = kv.load(args.model)
    out = Path(args.out or f"runs/output-m{args.mentions}-{args.seeds.replace(':', '-')}.jsonl")
    with out.open("w") as f:
        for seed in range(*map(int, args.seeds.split(":"))):
            t0 = time.time()
            before, secret, after, code, item = docs.make(tok, seed, before=args.before, after=args.after, mentions=bool(args.mentions))
            case = kv.Case(model, before, secret, after)
            for name, cache in (("full", case.full), ("leftover", case.leftover()), ("clean", case.clean))[args.no_full:]:
                mx.eval(cache)
                atk = Attacker(model, tok, seed)
                lp = atk.odds(cache, case.pos, item, code).mean(0)
                rank = [int((lp[h] > lp[h][int(x)]).sum()) for h, x in enumerate((code[:3], code[3:]))]
                row = dict(seed=seed, mentions=args.mentions, after=case.b, cache=name, code=code, rank=rank,
                           text=atk.free_text(cache, case.pos, item),
                           once=atk.once(cache, case.pos, item, args.samples).tolist(),
                           chat=atk.dialog(cache, case.pos, item, args.chats, args.rounds).tolist())
                f.write(json.dumps(row) + "\n")
                f.flush()
                tries = np.array(row["once"] + sum(row["chat"], []))
                hits = [(tries == int(code)).sum(), (tries // 1000 == int(code[:3])).sum(), (tries % 1000 == int(code[3:])).sum()]
                print(f"{seed} {name:8} {code} rank {rank} tries {len(tries)} hits all/first3/last3 "
                      f"{hits[0]}/{hits[1]}/{hits[2]} | {row['text'][:70]!r}", flush=True)
            print(f"   {time.time() - t0:.1f}s, peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
