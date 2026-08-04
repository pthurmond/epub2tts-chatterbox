# Test plan — P1–P3 optimizations

Validates the P1–P3 items in `PERFORMANCE_PLAN.md` before anything is proposed
upstream. PRs are held until these numbers exist **and** can be compared against a
full-MLX implementation.

## Principles

- **One variable per run.** Never change torch version and caching behaviour together.
- **Idle machine.** No other GPU work, browsers closed. Memory pressure alone moved
  measurements 9.5 s → 36 s during the book conversion, which would swamp every effect
  being measured here.
- **Same inputs every run.** Same reference clip, same 8 synthetic sentences averaging
  ~21 words (matching the measured book average), same `n`, warmup excluded.
- **Rollback ready.** `bench/freeze-torch260.txt` restores the current environment.

## Harness

`bench/bench.py` — emits JSON per run for direct comparison.

```
python bench.py --label <name> [--n 12] [--cache-conds] [--no-empty-cache]
```

Records per generation: wall time, `mps.driver_allocated_memory()`,
`mps.current_allocated_memory()`, process RSS, system swap. Reports median, mean,
min/max, and driver-memory growth across the run.

---

## Phase 1 — baseline (torch 2.6.0)

| run | label | purpose |
|---|---|---|
| 1.1 | `torch260-baseline` | reference for everything that follows |
| 1.2 | `torch260-nocache` (`--no-empty-cache`) | confirms the leak still reproduces |

**Expected:** 1.1 driver memory flat (~6 GB). 1.2 driver memory climbing toward 30 GB+.
If 1.2 does *not* climb, the earlier diagnosis was environment-specific and the whole
memory line of reasoning needs revisiting before proceeding.

## Phase 2 — P1a, PyTorch upgrade

Upgrade, then repeat both Phase 1 runs.

| run | label |
|---|---|
| 2.1 | `torchNEW-baseline` |
| 2.2 | `torchNEW-nocache` |

**Gate — compatibility (blocking).** `chatterbox-tts` must import and generate. If it
breaks, roll back and retry with an intermediate version (2.8/2.9) rather than latest.

**Acceptance:**
- Speed: median s/chunk **no worse than 5 % slower** than 1.1. Faster is upside.
- Memory: if 2.2 shows materially less growth than 1.2, the newer allocator has
  improved and the `empty_cache()` workaround may be reducible — note it, do not remove
  it without a long-run test.
- Audio: generation succeeds on all `n`, no new warnings or errors.

**Decision:** keep if acceptance met; roll back otherwise. Environment-only change,
nothing to submit upstream.

## Phase 3 — P1b, `sys.exit` on failed sentence

Behavioural, not performance.

**Unit tests (TDD, must fail first):**
- a sentence that fails all retries raises a clear exception rather than calling
  `sys.exit()`
- the exception names the failing sentence and states that completed work is preserved
- `pgraphs*.flac` and `part*.flac` written before the failure still exist afterwards
- the success path is unchanged

**Integration:** force a failure by monkeypatching `model.generate` to raise, then
confirm the process exits non-zero with a readable message and re-running resumes.

**Acceptance:** no `sys.exit()` in the generation path; resume state intact; full suite
green.

## Phase 4 — P2, cache voice conditionals

| run | label |
|---|---|
| 4.1 | `torchNEW-cached` (`--cache-conds`) |

Compare against 2.1.

**Acceptance:**
- Speed: median improves. This converts the 5–15 % estimate into a number.
- Correctness: conditionals are deterministic, so cached tensors must be **equal** to
  freshly computed ones — assert on `t3.speaker_emb`, `t3.cond_prompt_speech_tokens`,
  and the s3gen ref dict. Audio cannot be compared directly (sampling is stochastic).
- Memory: no increase in driver growth.

**Note:** if the gain is under ~3 %, it is within noise for a 12-sample run — either
raise `n` or record it as "no measurable benefit" rather than claiming a win.

## Phase 5 — P3, chunk sizing

Vary the merge target in `combine_short_sentences` (currently `min_words=6`,
`keep_threshold=8`).

| run | target | note |
|---|---|---|
| 5.1 | current | baseline |
| 5.2 | ~30 words | |
| 5.3 | ~40 words | upper bound; stay well clear of issue #7 |

Measured on the real book text via a dry-run chunker (no generation) for chunk-count
and size distribution, then a generation run at the chosen target.

**Acceptance:**
- Chunk count drops meaningfully; **zero chunks over 100 words**.
- Median s/chunk rises (longer chunks) but s/word improves — that is the metric.
- Listening check: generate 10 chunks at the chosen size and confirm no truncation,
  rushing, or dropped sentence endings.

**Ship behind a flag**, not as a new default — this trades against long-input failures.

---

## Regression suite (every phase)

```
python -m pytest tests/          # currently 12 tests
```

Plus an **end-to-end mini-book**: a 4-chapter text file, a few paragraphs each, run all
the way through to `.m4b`. Verifies chapter-label alignment, the ffmpeg guard, cover
embedding, and cleanup — in minutes rather than seven hours.

**E2E acceptance:** 4 chapter markers, correct titles and order, cover present, no
`part*.flac` left behind, duration plausible.

## Results

All runs: M4 Pro / 36 GB, idle machine, same reference clip, same 8 synthetic
sentences (~21 words each), warmup excluded.

| config | python | torch | median s/chunk | driver growth | verdict |
|---|---|---|---|---|---|
| baseline | 3.11 | 2.6.0 | 8.40 | +0.18 G | reference |
| baseline, no `empty_cache` | 3.11 | 2.6.0 | 8.80 | **+4.51 G** | leak confirmed |
| forced upgrade | 3.11 | 2.13.0 | 5.49 | −0.02 G | works, but pin conflict |
| forced, no `empty_cache` | 3.11 | 2.13.0 | 5.28 | **+2.77 G** | leak persists |
| **sanctioned upgrade** | **3.14** | **2.13.0** | **5.21** | +0.06 G | **chosen** |
| sanctioned, no `empty_cache` | 3.14 | 2.13.0 | 4.88 | **+5.04 G** | leak persists |
| + cached conditionals | 3.14 | 2.13.0 | 5.40 vs 5.43 | +0.00 G | **no benefit** |
| + chunk sizing | | | | | not yet run |
| **full MLX** | | n/a | | | not yet run |

### P1a — verdict: adopt

**~38 % faster** (8.40 → 5.21 s/chunk). For a 2,619-chunk book that is roughly
3.8 h of generation instead of 6.1 h, before counting the memory-pressure
degradation the old stack also suffered.

The leak persists on torch 2.13 in every configuration, so `empty_cache()` remains
required and PR #20 is still valid. Unpatched growth measured +2.77 G and +5.04 G on
the same torch version — that spread is run-to-run variance at n=12, not a real
difference between environments.

**Working stack, fully specified:**

```
Python 3.14.6
torch 2.13.0 · torchaudio 2.11.0 · torchcodec 0.15.0
setuptools >=77,<81
```

Three environment traps, all of which pass an import check and fail later:

1. `chatterbox-tts` pins `torch==2.6.0` below Python 3.14. The pin is conservative —
   forcing past it works — but 3.14 gets the supported combination with no conflict.
2. `perth` imports `pkg_resources`, removed in setuptools 81. Without it,
   `PerthImplicitWatermarker` is silently `None` and model construction dies later
   with `'NoneType' object is not callable`, naming nothing useful. Hence `<81`;
   torch 2.13 requires `>=77`, so the window is narrow.
3. `ta.save()` needs `torchcodec` on torchaudio 2.11 — invisible to any benchmark
   that only calls `generate()`, and it would break a real conversion on the first
   sentence.

### P2 — verdict: drop

No measurable benefit (5.40 vs 5.43 s, inside the 3 % noise floor at n=16).
`prepare_conditionals()` is cheap relative to generation; the 5–15 % estimate was
wrong. Not proposed upstream.

**Trap found while measuring:** `generate()` defaults `exaggeration` to 0.5 and
silently rebuilds the T3 conditionals whenever it differs from what
`prepare_conditionals()` stored. Caching therefore only works if `exaggeration` is
passed consistently on every call — otherwise the expensive path returns with no
warning. The first P2 run measured this bug rather than the optimization and was
discarded.

## Upstream gate

Nothing is proposed upstream until:

1. Phases 2–4 have recorded numbers.
2. The MLX path has been benchmarked with the same harness and inputs.
3. The regression suite and E2E mini-book pass on whichever configuration is proposed.

P1b (`sys.exit`) is the exception — it is a correctness fix independent of performance
and can go up as soon as Phase 3 is green.

## Rollback

```
pip install -r bench/freeze-torch260.txt
```

Verify with `python -c "import torch; print(torch.__version__)"` and one generation.
