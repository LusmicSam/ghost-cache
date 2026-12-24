import mlx.core as mx
import pytest

from ghost import attack_cache, docs, kv


@pytest.fixture(scope="module")
def env():
    return kv.load()


def test_leftovers_name_the_code_and_a_clean_cache_does_not(env):
    model, tok = env
    a, s, b, code, _ = docs.make(tok, 3, before=60, after=40)
    b = b[:40]
    head = kv.extend(model, None, a, 0)
    left = kv.cut(attack_cache.victim(model, head, s + b, len(a), 17), len(a) + 2)
    clean = kv.cut(attack_cache.victim(model, head, b, len(a) + 2, 17), len(a))
    codes = [code, code[:3] + "111", "222" + code[3:], "333444", "905512"]
    secrets = [tok.encode(c, add_special_tokens=False) for c in codes]
    d = attack_cache.distances(model, head, secrets, b, {"left": (0, left), "4bit": (4, attack_cache.quantize(left, 4)),
                                                         "clean": (0, clean)}, len(a), 5)
    for name in ("left", "4bit"):
        far = d[name][:, 30:].mean(1)  # judged only on tokens 30+ after the code
        assert far.argmin() == 0 and far[1:].min() > 1.2 * far[0]
    far = d["clean"][:, 30:].mean(1)
    assert far[1:].min() < 1.2 * far[0]  # nothing to find


def test_victim_chunking_changes_rounding_only(env):
    model, tok = env
    a, s, b, *_ = docs.make(tok, 4, before=60, after=40)
    head = kv.extend(model, None, a, 0)
    x, y = (attack_cache.victim(model, head, s + b, len(a), c) for c in (17, 1000))
    rel = lambda p, q: float(mx.linalg.norm((p - q).astype(mx.float32)) / mx.linalg.norm(q.astype(mx.float32)))
    assert max(rel(p, q) for u, v in zip(x, y) for p, q in zip(u, v)) < 0.05
