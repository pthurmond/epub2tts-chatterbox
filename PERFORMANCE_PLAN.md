# epub2tts-chatterbox — performance plan

Ordered by potential improvement. Confidence is flagged throughout: only a few of
these rest on numbers actually measured on this machine.

## Measured baseline

M4 Pro / 36 GB / macOS 26.5 / torch 2.6.0 / MPS, book = 55,741 words in 2,619 chunks.

| metric | value | source |
|---|---|---|
| generation, idle machine | **9.5 s/chunk** | measured, 6-sample median |
| generation, under memory pressure | **16.8 s/chunk** | observed mid-run |
| `torch.mps.empty_cache()` cost | 56 ms | measured |
| MPS driver mem, unpatched | 32 GB after 8 gens | measured |
| MPS driver mem, patched | 6.0–6.2 GB, flat | measured |
| wall clock, real run | ~10 h + restarts | observed |

Two separate costs are hiding in that gap: raw per-chunk speed, and a **43 % degradation**
(9.5 → 16.8 s) caused by memory pressure, plus restart overhead. Several items below
attack the second, which is cheaper to fix than the first.

---

## Ranked

Rows stay in order of **potential gain**. The **priority** column is the recommended
order to actually build them, which differs — it weighs effort, risk, confidence, and
dependencies. The biggest wins are also the most speculative and the most work, so they
are not where to start.

| # | Change | Est. gain | Confidence | Effort | Quality risk | Priority |
|---|---|---|---|---|---|---|
| 1 | Remote/cloud model backend | 3–10× | low (unmeasured) | high | none if same model | **P5** |
| 2 | MLX backend | 2–3× + removes leak | low (unmeasured) | high | differs from PyTorch output | **P4** |
| 3 | Upgrade PyTorch | recovers up to 43 % | medium | trivial | none | **P1** |
| 4 | Batching | 2–3× | low | high | possible (padding) | **P6** |
| 5 | Cache voice conditionals | 5–15 % | medium-high | low | none (bit-identical) | **P2** |
| 6 | Chunk sizing | 5–10 % | medium | low | some (long-input failures) | **P3** |
| 7 | Fix `sys.exit` on failed sentence | removes lost work | high | low | none | **P1** |

**Why the priorities land where they do**

- **P1 — upgrade PyTorch, fix `sys.exit`.** Both are hours of work at most. The upgrade
  might erase the single largest *practical* cost (the 43 % degradation plus restart
  overhead) for free, and the crash fix stops losing partial work to one bad sentence.
  Neither changes output. Do these before anything else.
- **P2 — cache conditionals.** Small, bit-identical, and pays off on every backend, so
  it is never wasted work regardless of which direction P4/P5 go.
- **P3 — chunk sizing.** Equally small but carries genuine long-input risk, so it wants
  care and a bounded target (~40 words), not a quick knob turn.
- **P4 — MLX backend.** Likely the best long-term local answer on Apple Silicon, and it
  also builds the backend abstraction that P5 then reuses. That shared groundwork is
  why it comes first despite a lower ceiling than remote.
- **P5 — remote backend.** Highest ceiling, but it inherits the abstraction from P4 and
  brings cost, privacy, provider-capability, and network-failure questions that none of
  the others do.
- **P6 — batching.** Deferred deliberately: it *increases* peak memory, and until the
  memory problem is genuinely fixed rather than worked around, it makes the current
  failure mode worse.

---

## 1. Remote / cloud model backend — 3–10×, unmeasured

Add a configuration option to run generation against a remote instance rather than
hardcoding local inference. An OpenAI-compatible API surface is the sensible contract:
widely implemented, and it keeps the door open to self-hosting.

**Design notes**
- Backend selection via config/env, not a code edit: `local-mps`, `local-cuda`,
  `remote`.
- **Guardrail the model allowlist.** An arbitrary endpoint returning arbitrary audio
  is a correctness and safety problem — restrict to known-good model identifiers and
  fail loudly on anything else.
- Voice cloning is the hard part: the reference clip has to reach the remote side, and
  not every hosted TTS API accepts arbitrary speaker audio. This constrains which
  providers are viable more than raw speed does.
- Falls back to local cleanly when unconfigured.

**Caveats:** per-book cost (small — a few dollars at typical GPU rental rates); upload of
book text and a voice sample to a third party, which is a privacy/terms question worth a
deliberate decision; network failure becomes a new failure mode for a multi-hour job, so
the resume logic matters more, not less.

## 2. MLX backend — 2–3× plus the leak disappears, unmeasured

MLX is Apple's own framework, built for unified memory rather than ported from a
CUDA-shaped design. A Chatterbox port exists in `mlx-audio` (including a "Turbo"
variant and an fp16 community build) with voice cloning support.

The compelling part is not only speed: **it avoids the PyTorch MPS allocator entirely**,
which is what is currently leaking, degrading throughput 43 %, and forcing restarts.

**Design notes**
- Must be additive. CUDA and MPS paths stay working — this is a third backend behind
  the same interface, selected by config, not a replacement.
- The cloning API differs (wants a `ref_text` transcript alongside reference audio),
  so the backend interface has to accommodate that rather than assume Chatterbox's
  signature.
- Output will differ subtly from PyTorch Chatterbox. **Never switch backends mid-book** —
  chapters would not match. Backend belongs in the resume state so a partially
  converted book refuses to continue on a different one.

**Long-term this is likely the best local option on Apple Silicon.**

## 3. Upgrade PyTorch — recovers up to 43 %, trivial effort

Currently on 2.6.0. Later releases have had MPS allocator fixes. If one of them
addresses the unexplained `other allocations` growth (41.79 GB at failure, outside the
cache `empty_cache()` controls), the degradation and the restarts both go away with no
code change and no output change.

**Do this first.** Highest ratio of possible payoff to effort of anything on the list.
Test by running one chapter and comparing s/chunk against the 9.5 s baseline, plus
watching `torch.mps.driver_allocated_memory()` over ~30 minutes.

## 4. Batching — 2–3×, high effort, quality risk

`generate()` handles one item at a time, so the GPU is underutilised on short chunks.
Batching is where the remaining local headroom is.

Against it: needs changes inside Chatterbox rather than epub2tts; padding variable-length
sequences can alter output, so "lossless" is not guaranteed; and it **raises peak
memory**, which is exactly the resource already failing. Worth revisiting only after
the memory issue is genuinely fixed.

## 5. Cache voice conditionals — 5–15 %, low effort, zero quality risk

`prepare_conditionals()` re-runs on every chunk — decoding the reference MP3, resampling
44.1k→24k→16k, and running two forward passes — 2,619 times for an identical result.
It is deterministic, so caching is **bit-identical**, not an approximation.

Call it once, then `generate()` without `audio_prompt_path`. Helps on every backend, so
it is worth doing regardless of which of 1–3 lands. The 5–15 % range is an estimate: the
memory comparison ran in both modes but was never timed, so this needs a benchmark.

## 6. Chunk sizing — 5–10 %, low effort, some quality risk

2,619 chunks average ~21 words. Merging toward ~40 would cut call count roughly a third
and amortise fixed per-call overhead. Total audio is unchanged, so the gain is purely
in overhead — and shrinks once #5 lands.

Bounded by long-input degradation (upstream issue #7). Stay well under 100 words; the
746-word chunk that was removed from this book is the failure mode to avoid.

## 7. Fix `sys.exit` on a failed sentence — not speed, but lost time

After three failed attempts `chatterbox_read` gives up without raising; the paragraph
combine then hits the missing file and calls `sys.exit()`. One transient failure kills a
multi-hour run. Raising properly — or retrying at paragraph level — converts a fatal
error into a recoverable one and removes the need for an external restart supervisor for
this class of failure.

---

## Excluded by the no-quality-loss constraint

Listed for completeness, since they are the largest remaining levers:

- **`cfg_weight = 0`** — classifier-free guidance costs two forward passes per sampling
  step. Disabling it could approach 2×, and changes the audio.
- **Quantization** (3–8 bit available in mlx-audio) — faster and smaller, with TTS
  artefacts a real risk.

## Suggested sequence

1. Upgrade PyTorch, measure. Cheapest possible test of the biggest local problem.
2. Land #5 and #7 — small, safe, backend-independent.
3. Prototype the backend abstraction, with MLX as the second implementation and CUDA
   untouched. Benchmark against 9.5 s/chunk.
4. Add the remote backend behind the same interface, with a model allowlist.
5. Revisit batching only once memory is genuinely fixed.

## What still needs measuring

- Actual s/chunk on MLX, CUDA, and a remote endpoint — every multiplier above is an
  expectation, not a measurement.
- Real cost of `prepare_conditionals()` per chunk.
- What the 41.79 GB of `other allocations` actually is. The current fix bounds PyTorch's
  own cache and is demonstrably partial.
