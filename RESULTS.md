# Is a secret really gone after you delete it from an LLM's cache?

Draft notes, 24 Dec 2026. Mainly one model (Llama-3.2-3B-Instruct, 4-bit), repeated on Llama-3.1-8B-Instruct and
Qwen3-1.7B (both 4-bit). One kind of secret (a random 6-digit code: two tokens for Llama, six for Qwen), documents of
about 200-900 tokens, one Mac. Sections 1-3 are the 3B model.

**Short answer: no.** Recomputing one token after the hole brings the leak in the model's answers down to about luck.
The cache itself still gives the code away 384 tokens later. Only recomputing everything after it removed it.

## Setup
A model reads a document with a code in it. The code's entries are then removed from the KV cache. Three caches:
- **full**: the code is still there. The model says it in 408 of 448 tries (one document).
- **leftover**: the code's entries are gone, everything after it is untouched.
- **clean**: everything after the code recomputed without it. It never saw the code, so it shows what luck scores.

## 1. Attacker who only reads answers
Ask the leftover cache many times, ask your own code-free copy the same, and guess the numbers that became more common.

Live, 30 new documents, 1,000 printed answers per cache, first three digits:

| guesses allowed | deleted code | other documents' codes (luck) |
|---|---|---|
| 1 | 6.7% | 0.0% |
| 10 | 26.7% | 1.2% |
| 100 | 53.3% | 10.1% |

From the model's exact odds, 40 documents per row. Average rank of the true first three digits, chance = 500:

| later text | rank | z against chance |
|---|---|---|
| mentions the code (without giving it), right after it | 170 | 7.2 |
| mentions it, spread over 400 tokens | 249 | 5.5 |
| never mentions it, nothing else follows | 269 | 5.1 |
| never mentions it, 400 more tokens | 269 | 5.1 |

- The first row was the test fixed before the data was seen; the others are secondary.
- The last three digits never leaked this way (ranks 473-547).
- The whole code was printed in 1 of 30 documents (twice in 1,048 answers).
- "Wrong, try again" inside one chat did not help: 2 of 30 on leftover, 2 of 30 on clean.

## 2. Attacker who holds the leftover cache
Rerun the text with a guessed code and compare the states after it with the leftovers. The halves can be found one at a
time, and the right code fits several times better than any other, so the attacker knows when to stop.

| tokens recomputed after the code | full codes recovered (searching all 10^6) | guesses needed |
|---|---|---|
| 0 | 11 of 11 | 10,000 at most |
| 1 | 1 of 2 | 2,000 (the miss stopped at 6,000; its first half ranked 201st) |
| 8 | 2 of 2 | 2,000 |
| 32 | 2 of 2 | 2,000 |

Two of the 11 were missed by an earlier version that gave up after five first halves, and found when it kept going.

## 3. How much must be recomputed?

| tokens recomputed | answers: average rank | cache: right code picked | same, cache stored in 4-bit |
|---|---|---|---|
| 0 | 249 | 8/8 | 8/8 |
| 1 | 445 (z 1.2) | not run | not run |
| 8 | not run | 8/8 | 8/8 |
| 32 | 467 (z 0.7) | 8/8 | 8/8 |
| 128 | 465 (z 0.8) | 8/8 | 8/8 |
| 384 | not run | 8/8 | 8/8 |
| all (clean) | 482 | 0/8 | - |

The cache columns choose among at most 16 codes, most of them sharing half of the real one. The victim's cache was
computed in different chunks from the attacker's, so rounding differs as it would between machines. The fit gets weaker
with distance (the next-best code is 5.6x worse at 0 tokens, 2.3x at 384) but did not reach the noise.

## 4. Other models

| model | full code found, new documents | right code picked after 384 tokens recomputed | answers: average rank (chance 500) |
|---|---|---|---|
| Llama 3B | 11 of 11 (section 2) | 8/8 | 170 (z 7.2) |
| Llama 8B | 5 of 5 | 4/4, also in 8-bit and 4-bit | 366 (z 2.9) |
| Qwen 1.7B | 6 of 6 | 6/6, by about 1% | not run |

- The first full search did worse here: 3 of 5 on the 8B and 1 of 6 on Qwen, within 21,000 tries. It ranked first halves
  using a single made-up second half. Averaging over 8 moved the right one from ranks 28-599 (0 = first) to 0-1. That change was
  chosen on five of the failed documents, so the table counts only documents not used for it (seeds 20-25).
- False alarms: the same search on clean caches named no code in 6 of 6 runs (3B x3, Qwen x2, 8B x1).
- Qwen's trace is nearly buried: its weights are bfloat16, and its rounding error is about 9 times Llama's. With fewer
  than 384 tokens recomputed it was picked in 5 of 6.
- The 8B's answers leak less than the 3B's on the same 40 documents. Two models do not show that size is the reason.

## 5. Does noise help?
Random noise on every state after the hole, 8 documents. Quoting = share of 128 later tokens the model repeats correctly.

| noise next to the state itself | right code picked (of at most 16) | using only tokens 129+ | quoting |
|---|---|---|---|
| none | 8/8 | 8/8 | 95% |
| 0.03 | 8/8 | 8/8 | 95% |
| 0.1 | 8/8 | 8/8 | 94% |
| 0.3 | 8/8 | 8/8 | 94% |
| 1 | 8/8 | 8/8 | 6% |
| 3 | 8/8 | 8/8 | 0% |

With everything after the hole thrown away, quoting is 40%. So noise ruins the memory before it hides the code. Each
candidate gets the same noise, and the attacker averages over tens of thousands of numbers per token.

## Limits
- Three fairly small models, one secret format. Long random secrets cannot be searched like this and were not tested.
- The attacker knows the model and the text around the hole. Different hardware was imitated, not used.
- "About luck" after recomputing one token means not distinguishable with 40 documents, not proven zero.
- The recomputed-cache full searches are two documents each.

## Known before this
Rebuilding text from an intact cache by trying candidates: "Shadow in the Cache" (arXiv 2508.09442). Later tokens keep
acting on an overwritten value: "Models Take Notes at Prefill" (2606.17107). Cheap erasing judged by the answers:
KVEraser (2606.17034), 2609.17983. What was not found: measuring whether an erased secret can still be recovered, and
the gap between "stops showing in answers" and "gone from the cache". That check was abstracts and keyword searches,
not full reads.
