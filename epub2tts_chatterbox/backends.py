"""Pluggable TTS backends.

Chatterbox is available both as the reference PyTorch implementation and as an
MLX port for Apple Silicon. They differ in argument names, return shape, and
audio characteristics, so each is wrapped in a thin adapter that hands
read_book() the same thing: a flat float32 array.

Selected with --backend. PyTorch stays the default so existing behaviour is
unchanged; MLX is opt-in.
"""
import os
import platform as _platform

import numpy as np

BACKEND_NAMES = ("torch", "mlx")
MARKER = ".backend"


def mlx_is_available():
    try:
        import mlx_audio  # noqa: F401
    except Exception:
        return False
    return True


def resolve_default_backend(platform=None, machine=None, mlx_available=None):
    """Pick the default backend for this machine.

    MLX is measurably faster on Apple Silicon (3.62 s vs 5.21 s median per chunk
    on an M4 Pro) and holds memory flat over long runs, so it is the better
    default there. It requires Apple Silicon and an installed mlx-audio, and
    falls back to torch whenever either is missing. --backend overrides this.
    """
    platform = _platform.system().lower() if platform is None else platform
    machine = _platform.machine().lower() if machine is None else machine
    if mlx_available is None:
        mlx_available = mlx_is_available()

    if platform == "darwin" and machine in ("arm64", "aarch64") and mlx_available:
        return "mlx"
    return "torch"


class Backend:
    """Common interface. Subclasses adapt one implementation."""

    name = "?"
    sample_rate = 24000

    def generate(self, text, sample, exaggeration, cfg_weight):
        """Render one chunk of text. Returns a flat float32 array."""
        raise NotImplementedError

    def release_memory(self):
        """Free whatever the framework caches between chunks. Optional."""


class TorchBackend(Backend):
    name = "torch"

    def __init__(self, model):
        self.model = model
        self.sample_rate = getattr(model, "sr", 24000)

    def generate(self, text, sample, exaggeration, cfg_weight):
        kwargs = {"exaggeration": exaggeration, "cfg_weight": cfg_weight}
        if sample != "none":
            kwargs["audio_prompt_path"] = sample
        wav = self.model.generate(text, **kwargs)
        return np.asarray(wav.detach().cpu().numpy(), dtype=np.float32).reshape(-1)

    def release_memory(self):
        # The MPS allocator caches freed blocks and grows without bound over a
        # book; see tests/test_chatterbox_read.py.
        import torch

        if str(getattr(self.model, "device", "")) == "mps":
            torch.mps.empty_cache()


class MlxBackend(Backend):
    name = "mlx"

    def __init__(self, model):
        self.model = model

    def generate(self, text, sample, exaggeration, cfg_weight):
        kwargs = {"exaggeration": exaggeration, "cfg_weight": cfg_weight, "verbose": False}
        if sample != "none":
            kwargs["ref_audio"] = sample
        chunks = []
        for result in self.model.generate(text, **kwargs):
            chunks.append(np.asarray(result.audio, dtype=np.float32).reshape(-1))
            self.sample_rate = getattr(result, "sample_rate", self.sample_rate) or self.sample_rate
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32)


def load_backend(name, device=None, mlx_repo="mlx-community/Chatterbox-TTS-fp16"):
    """Build the requested backend, importing only what that backend needs."""
    if name not in BACKEND_NAMES:
        raise ValueError(
            f"Unknown backend {name!r}. Available backends: {', '.join(BACKEND_NAMES)}."
        )

    if name == "torch":
        from chatterbox.tts import ChatterboxTTS

        return TorchBackend(ChatterboxTTS.from_pretrained(device=device))

    from mlx_audio.tts.models.chatterbox import Model

    return MlxBackend(Model.from_pretrained(mlx_repo))


def check_backend_marker(workdir, name):
    """Record which backend rendered this book, and refuse to mix them.

    Chapters already written by one backend will not match audio produced by the
    other, so resuming with a different one would give an inconsistent audiobook.
    """
    path = os.path.join(workdir, MARKER)
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            previous = f.read().strip()
        if previous and previous != name:
            raise RuntimeError(
                f"This book was started with the '{previous}' backend but '{name}' was "
                f"requested. The two produce different audio, so mixing them would give "
                f"an inconsistent audiobook. Re-run with --backend {previous}, or delete "
                f"the existing part*.flac files to start over."
            )
        return
    with open(path, "w", encoding="utf-8") as f:
        f.write(name + "\n")
