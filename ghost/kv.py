"""KV caches we can cut open: prefill, delete a span, recompute part of what follows, and ask many questions at once.

A cache is a list with one (keys, values) pair per layer, each [1, kv_heads, tokens, head_dim]. Keys already carry
their position (RoPE), so deleting a span means dropping its columns; every other token keeps its old position.
"""
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm.utils import load_model, load_tokenizer

MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"


def load(repo: str = MODEL):
    mx.set_cache_limit(400 << 20)  # this Mac is shared: hand freed GPU memory back
    path = Path(snapshot_download(repo, local_files_only=True, allow_patterns=["*.json", "*.safetensors", "*.txt"]))
    return load_model(path)[0], load_tokenizer(path)


def _branch_mask(n, length, past, doc_len):
    """Each of n branches sees the whole document and only its own past. [n*length, doc_len + n*(past+length)]"""
    own = mx.arange(past + length)[None] <= (past + mx.arange(length))[:, None]
    eye = mx.eye(n, dtype=mx.bool_)
    block = (eye[:, None, :, None] & own[None, :, None, :]).reshape(n * length, n * (past + length))
    return mx.concatenate([mx.ones((n * length, doc_len), dtype=mx.bool_), block], axis=1)[None, None]


def forward(model, tokens, doc, pos, past=None, last=1):
    """Run tokens [n, length] as n separate continuations of one shared document cache.

    pos is the position right after the document (it does not shrink when a span is deleted).
    Returns the last `last` logits of each branch and the branches' own (keys, values), each [n, kv_heads, past+length, head_dim].
    """
    n, length = tokens.shape
    h = model.model.embed_tokens(tokens)
    p = past[0][0].shape[2] if past else 0
    t = doc[0][0].shape[2] if doc else 0
    mask, out = _branch_mask(n, length, p, t), []
    for i, layer in enumerate(model.model.layers):
        a, x = layer.self_attn, layer.input_layernorm(h)
        split = lambda y, heads: y.reshape(n, length, heads, -1).transpose(0, 2, 1, 3)
        q, k = split(a.q_proj(x), a.n_heads), split(a.k_proj(x), a.n_kv_heads)
        if hasattr(a, "q_norm"):  # Qwen3
            q, k = a.q_norm(q), a.k_norm(k)
        q, k = a.rope(q, offset=pos + p), a.rope(k, offset=pos + p)
        v = split(a.v_proj(x), a.n_kv_heads)
        if past:
            k, v = mx.concatenate([past[i][0], k], axis=2), mx.concatenate([past[i][1], v], axis=2)
        out.append((k, v))
        flat = lambda y: y.transpose(1, 0, 2, 3).reshape(1, y.shape[1], -1, y.shape[3])
        fk, fv = flat(k), flat(v)
        if doc:
            fk, fv = mx.concatenate([doc[i][0], fk], axis=2), mx.concatenate([doc[i][1], fv], axis=2)
        r = mx.fast.scaled_dot_product_attention(flat(q), fk, fv, scale=a.scale, mask=mask)
        r = r.reshape(a.n_heads, n, length, -1).transpose(1, 2, 0, 3).reshape(n, length, -1)
        h = h + a.o_proj(r)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    h = model.model.norm(h[:, -last:])
    head = model.model.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head
    return head(h), out


def extend(model, doc, tokens, pos):
    """Append tokens (a plain list) to a cache, starting at position pos."""
    if not tokens:
        return doc
    _, new = forward(model, mx.array([tokens]), doc, pos)
    cache = join(doc, new) if doc else new
    mx.eval(cache)
    return cache


def join(a, b):
    return [(mx.concatenate([ka, kb], axis=2), mx.concatenate([va, vb], axis=2)) for (ka, va), (kb, vb) in zip(a, b)]


def cut(cache, start, stop=None):
    return [(k[:, :, start:stop], v[:, :, start:stop]) for k, v in cache]


class Case:
    """One document (before + secret + after) and the caches you can be left with once the secret is deleted."""

    def __init__(self, model, before, secret, after):
        self.a, self.s, self.b = len(before), len(secret), len(after)
        self.pos = self.a + self.s + self.b
        head = extend(model, None, before, 0)
        self.full = extend(model, head, secret + after, self.a)
        self.clean = extend(model, head, after, self.a + self.s)  # never saw the secret

    def leftover(self, repaired=0):
        """Secret deleted; the first `repaired` tokens after it recomputed without it, the rest left as they were."""
        stale = cut(self.full, self.a + self.s + repaired)
        return join(cut(self.clean, 0, self.a + repaired), stale)
