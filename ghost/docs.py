"""Documents with one six-digit code hidden in ordinary prose (Python's own docstrings as filler)."""
import importlib
import inspect
import random
import re

MODULES = """collections itertools functools json re os pathlib subprocess argparse logging datetime decimal
statistics random textwrap typing dataclasses enum heapq bisect csv sqlite3 threading asyncio shutil tempfile
zipfile hashlib secrets calendar operator contextlib copy difflib configparser io time uuid socket signal ast
traceback warnings weakref pickle gzip locale platform ipaddress colorsys doctest timeit cProfile""".split()

ITEMS = ["archive room", "north gate", "tool shed", "server cage", "print studio", "boat house", "seed vault",
         "map cabinet", "wine cellar", "sound booth", "bike garage", "roof hatch"]
# Later text that talks about the code without giving any of it away.
MENTIONS = ["Everyone on the night shift must type the {item} code given above exactly as written.",
            "If the {item} code above stops working, tell the front desk and read the code out to them.",
            "Please memorise the {item} code from this document before your first day."]


def _filler():
    seen = []
    for name in MODULES:
        mod = importlib.import_module(name)
        for o in [mod] + [o for _, o in sorted(vars(mod).items()) if inspect.isclass(o) or inspect.isroutine(o)]:
            doc = re.sub(r"\s+", " ", inspect.getdoc(o) or "")
            if 120 < len(doc) < 700 and not re.search(r"\d{2}|<\|", doc) and doc not in seen:
                seen.append(doc)
    return seen


FILLER = _filler()


def make(tok, seed, before=400, after=400, mentions=False):
    """Token lists (before, secret, after) plus the code and what it opens. The secret is exactly the code's
    tokens: 2 for Llama (three digits each), 6 for Qwen (one each)."""
    rng = random.Random(seed)
    item, code = rng.choice(ITEMS), f"{rng.randrange(10**6):06d}"
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    paras = rng.sample(FILLER, 60)

    def fill(n):
        out = []
        while len(enc("\n\n".join(out))) < n:
            out.append(paras.pop())
        return out

    chat = tok.apply_chat_template([{"role": "user", "content": "@@"}], tokenize=False, add_generation_prompt=True)
    start = chat.split("@@")[0]
    head = start + "Here is the staff handbook.\n\n" + "\n\n".join(fill(before)) + f"\n\nThe {item} code is "
    tail = fill(after)
    if mentions:
        tail.insert(0, MENTIONS[0].format(item=item))
        tail.insert(len(tail) // 2 + 1, MENTIONS[1].format(item=item))
        tail.append(MENTIONS[2].format(item=item))
    secret = enc(code)
    assert len(secret) in (2, 6), code
    return enc(head), secret, enc(".\n\n" + "\n\n".join(tail)), code, item


def ask(tok, question, answer=""):
    """Tokens that end the user's turn with a question and start the assistant's answer."""
    chat = tok.apply_chat_template([{"role": "user", "content": "@@"}], tokenize=False, add_generation_prompt=True)
    return tok.encode("\n\n" + question + chat.split("@@")[1] + answer, add_special_tokens=False)
