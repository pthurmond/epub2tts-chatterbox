import numpy as np
import pytest

from epub2tts_chatterbox import backends


class FakeTorchModel:
    """Stands in for ChatterboxTTS: returns a tensor-like object."""

    sr = 24000

    def __init__(self):
        self.calls = []

    def generate(self, text, **kwargs):
        self.calls.append((text, kwargs))

        class _Wav:
            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return np.zeros((1, 100), dtype=np.float32)

        return _Wav()


class FakeMlxResult:
    def __init__(self, n):
        self.audio = np.zeros(n, dtype=np.float32)
        self.sample_rate = 24000


class FakeMlxModel:
    """Stands in for mlx_audio Chatterbox: yields chunks."""

    def __init__(self):
        self.calls = []

    def generate(self, text, **kwargs):
        self.calls.append((text, kwargs))
        yield FakeMlxResult(60)
        yield FakeMlxResult(40)


def test_unknown_backend_names_the_valid_options():
    with pytest.raises(ValueError, match="mlx"):
        backends.load_backend("tensorflow")


def test_torch_backend_passes_the_voice_sample_and_tuning_through():
    model = FakeTorchModel()
    b = backends.TorchBackend(model)

    b.generate("Hello there.", "voice.mp3", exaggeration=0.7, cfg_weight=0.4)

    text, kwargs = model.calls[0]
    assert text == "Hello there."
    assert kwargs["audio_prompt_path"] == "voice.mp3"
    assert kwargs["exaggeration"] == 0.7
    assert kwargs["cfg_weight"] == 0.4


def test_torch_backend_omits_the_sample_when_using_the_built_in_voice():
    model = FakeTorchModel()
    b = backends.TorchBackend(model)

    b.generate("Hello there.", "none", exaggeration=0.7, cfg_weight=0.4)

    _, kwargs = model.calls[0]
    assert "audio_prompt_path" not in kwargs


def test_mlx_backend_uses_ref_audio_and_joins_the_streamed_chunks():
    """MLX yields audio in pieces and names the argument differently."""
    model = FakeMlxModel()
    b = backends.MlxBackend(model)

    audio = b.generate("Hello there.", "voice.mp3", exaggeration=0.7, cfg_weight=0.4)

    text, kwargs = model.calls[0]
    assert kwargs["ref_audio"] == "voice.mp3"
    assert kwargs["exaggeration"] == 0.7
    assert audio.shape[0] == 100          # 60 + 40, concatenated


def test_both_backends_return_a_flat_float32_array():
    """read_book writes these straight to disk, so the shape must not vary."""
    for b in (backends.TorchBackend(FakeTorchModel()), backends.MlxBackend(FakeMlxModel())):
        audio = b.generate("Hello there.", "voice.mp3", exaggeration=0.7, cfg_weight=0.4)
        assert audio.ndim == 1
        assert audio.dtype == np.float32


def test_backends_report_their_name():
    assert backends.TorchBackend(FakeTorchModel()).name == "torch"
    assert backends.MlxBackend(FakeMlxModel()).name == "mlx"


# --- default selection ------------------------------------------------------

def test_apple_silicon_defaults_to_mlx():
    """MLX is measurably faster on Apple Silicon, so it is the better default there."""
    assert backends.resolve_default_backend(
        platform="darwin", machine="arm64", mlx_available=True) == "mlx"


def test_apple_silicon_without_mlx_installed_falls_back_to_torch():
    """mlx-audio is optional; its absence must not break the default path."""
    assert backends.resolve_default_backend(
        platform="darwin", machine="arm64", mlx_available=False) == "torch"


def test_intel_macs_use_torch():
    """The MLX port requires Apple Silicon."""
    assert backends.resolve_default_backend(
        platform="darwin", machine="x86_64", mlx_available=True) == "torch"


def test_non_mac_platforms_use_torch():
    assert backends.resolve_default_backend(
        platform="linux", machine="x86_64", mlx_available=True) == "torch"


# --- resume guard -----------------------------------------------------------

def test_first_run_records_the_backend(tmp_path):
    backends.check_backend_marker(str(tmp_path), "mlx")
    assert (tmp_path / ".backend").read_text().strip() == "mlx"


def test_resuming_with_a_different_backend_is_refused(tmp_path):
    """Chapters already rendered by one backend would not match the rest."""
    backends.check_backend_marker(str(tmp_path), "torch")

    with pytest.raises(RuntimeError, match="torch"):
        backends.check_backend_marker(str(tmp_path), "mlx")


def test_resuming_with_the_same_backend_is_allowed(tmp_path):
    backends.check_backend_marker(str(tmp_path), "torch")
    backends.check_backend_marker(str(tmp_path), "torch")
