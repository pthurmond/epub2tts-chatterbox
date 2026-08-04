# Dependency changes for the torch 2.13 / Python 3.14 stack

Why `requirements.txt` changed, and the constraints that are not expressible there.

Measured result of this stack: **~38 % faster** (5.21 s vs 8.40 s median per chunk on
an M4 Pro). Numbers in `TEST_PLAN.md`.

## Changes to `requirements.txt`

| package | was | now | why |
|---|---|---|---|
| `setuptools` | `>=69.0.0,<72` | `>=77,<81` | torch 2.13 requires `>=77.0.3`. Upper bound stays because `perth` imports `pkg_resources`, removed in setuptools 81. |
| `torchcodec` | *(absent)* | `>=0.15.0` | torchaudio 2.11 routes `ta.save()` through TorchCodec. Without it every write fails. |

Nothing else changed. `torch` and `torchaudio` are still pulled transitively by
`chatterbox-tts` rather than pinned here.

## Constraints that live outside requirements.txt

### Python 3.14 is required to get torch 2.13

`chatterbox-tts` 0.1.7 declares:

```
torch==2.6.0    ; python_version <  "3.14"
torch>=2.9.0    ; python_version >= "3.14"
```

Below 3.14 the pin is exact. Forcing a newer torch on 3.11 does work — the pin appears
conservative rather than a genuine incompatibility — but it leaves pip reporting an
unresolved conflict. On 3.14 the same versions install cleanly through the supported
branch, so that is the configuration recorded in
`requirements-torch213-py314.txt`.

Note the README still says Python 3.12; that is inconsistent with both the 3.11 venv
that was in use and the 3.14 required here.

### The setuptools window is narrow and both ends bite

```
>=77   torch 2.13.0 requires it
 <81   perth imports pkg_resources, which setuptools 81 removed
```

Outside that window the failure is **silent at import and fatal later**: `perth`
swallows the `ImportError` and leaves `PerthImplicitWatermarker` set to `None`, so the
first symptom is

```
TypeError: 'NoneType' object is not callable
```

raised from `ChatterboxTTS.__init__`, naming nothing that points at setuptools.

### torchaudio 2.11 with torch 2.13 is correct

Not a mismatch. torchaudio's versioning diverged from torch, and this is the pairing pip
resolves on the supported branch.

## Failure modes, and why each is easy to miss

Each of these passes `import` and fails later:

| trap | symptom | when it surfaces |
|---|---|---|
| torch pin forced on <3.14 | pip conflict warning only | never, at runtime |
| setuptools ≥81 | `'NoneType' object is not callable` | model construction |
| `torchcodec` missing | `ImportError: TorchCodec is required for save_with_torchcodec` | first sentence written |

The `torchcodec` one is the sharpest: benchmarks that only call `generate()` pass
completely while every real conversion dies on its first sentence. It was found only by
testing `ta.save()` deliberately.

## Install

```bash
pyenv install 3.14.6
~/.pyenv/versions/3.14.6/bin/python3.14 -m venv .venv314
.venv314/bin/pip install -r requirements-torch213-py314.txt   # exact, verified
.venv314/bin/pip install --no-deps .
```

`--no-deps` on the last step avoids re-resolving the stack. Installing normally also
works now that the setuptools bound is corrected.

## Verified on this stack

- 15 unit tests pass
- end-to-end conversion of a 4-chapter book produces a valid `.m4b`: correct chapter
  count, titles and order, cover embedded, all intermediate files cleaned up

## If this goes upstream

Three pins across three packages all assume torch 2.6:

1. `chatterbox-tts` — `torch==2.6.0` below Python 3.14, conservative in practice.
2. `perth` — `pkg_resources` usage forces `setuptools<81`.
3. this repo — `setuptools<72`, which directly contradicts torch 2.13's `>=77`.

Only the third is ours to fix. The others need either upstream changes or a documented
Python 3.14 requirement. Worth checking whether any of this explains issue #9
("pip install fails when building pkuseg on macOS").
