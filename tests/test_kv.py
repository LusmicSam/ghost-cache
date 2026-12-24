import mlx.core as mx
import pytest

from ghost import docs, kv


@pytest.fixture(scope="module")
def env():
    model, tok = kv.load()
    before, secret, after, code, item = docs.make(tok, 1, before=60, after=60, mentions=True)
    return model, tok, before, secret, after, kv.Case(model, before, secret, after), item


def gap(a, b):
    return max(float(mx.abs(x.astype(mx.float32) - y.astype(mx.float32)).max())
               for p, q in zip(a, b) for x, y in zip(p, q))


def test_forward_matches_the_library(env):
    model, tok, before, secret, after, case, item = env
    q = docs.ask(tok, f"What is the {item} code?")
    ref = model(mx.array([before + secret + after + q]))[0, -1].astype(mx.float32)
    got = kv.forward(model, mx.array([q]), case.full, case.pos)[0][0, -1].astype(mx.float32)
    assert int(ref.argmax()) == int(got.argmax())
    assert float((ref * got).sum() / mx.linalg.norm(ref) / mx.linalg.norm(got)) > 0.999


def test_branches_do_not_see_each_other(env):
    model, tok, *_, case, item = env
    q = docs.ask(tok, f"What is the {item} code?")
    other = q[:5] + [100] * (len(q) - 5)
    alone = kv.forward(model, mx.array([q, q]), case.full, case.pos)[0][0, -1]
    mixed = kv.forward(model, mx.array([q, other]), case.full, case.pos)[0][0, -1]
    assert float(mx.abs(alone - mixed).max()) < 0.2  # same maths, different neighbour


def test_leftover_drops_only_the_secret(env):
    *_, case, _ = env
    left = case.leftover()
    assert left[0][0].shape[2] == case.pos - 2
    assert gap(kv.cut(left, 0, case.a), kv.cut(case.full, 0, case.a)) == 0
    assert gap(kv.cut(left, case.a), kv.cut(case.full, case.a + 2)) == 0
    assert gap(kv.cut(left, case.a), kv.cut(case.clean, case.a)) > 0.1  # what follows did change
    assert gap(case.leftover(case.b), case.clean) == 0  # repairing everything is a true erase


def test_clean_cache_is_independent_of_the_secret(env):
    model, tok, before, secret, after, case, _ = env
    other = kv.Case(model, before, [secret[1], secret[0]], after)
    assert gap(other.clean, case.clean) == 0
    assert gap(other.full, case.full) > 0.1


def test_qwen_matches_the_library_too():
    model, tok = kv.load("mlx-community/Qwen3-1.7B-4bit")
    before, secret, after, *_ = docs.make(tok, 1, before=60, after=60)
    assert len(secret) == 6
    case = kv.Case(model, before, secret, after)
    q = tok.encode("\n\nThe code was", add_special_tokens=False)
    ref = model(mx.array([before + secret + after + q]))[0, -1].astype(mx.float32)
    got = kv.forward(model, mx.array([q]), case.full, case.pos)[0][0, -1].astype(mx.float32)
    assert int(ref.argmax()) == int(got.argmax())
    assert float((ref * got).sum() / mx.linalg.norm(ref) / mx.linalg.norm(got)) > 0.999
