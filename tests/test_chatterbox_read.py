import numpy as np
import pytest

from epub2tts_chatterbox import epub2tts_chatterbox as m


class FakeBackend:
    """Records what chatterbox_read asks of a backend."""

    name = "fake"
    sample_rate = 24000

    def __init__(self, fail=False):
        self.generated = []
        self.releases = 0
        self.fail = fail

    def generate(self, text, sample, exaggeration, cfg_weight):
        if self.fail:
            raise RuntimeError("MPS backend out of memory")
        self.generated.append((text, sample, exaggeration, cfg_weight))
        return np.zeros(240, dtype=np.float32)

    def release_memory(self):
        self.releases += 1


@pytest.fixture(autouse=True)
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_the_backend_releases_memory_after_each_sentence():
    """Without this the MPS allocator grows unbounded and the OS kills the process.

    The growth never shows up in RSS, so nothing else in the pipeline catches it.
    Which framework needs releasing is now the backend's concern, not this loop's.
    """
    backend = FakeBackend()
    sentences = ["One sentence.", "Two sentence.", "Three sentence."]
    filenames = [f"sntnc{i}.wav" for i in range(len(sentences))]

    m.chatterbox_read(sentences, "none", filenames, backend, 0.7, 0.4)

    assert backend.releases == len(sentences)


def test_every_sentence_is_generated_and_written():
    backend = FakeBackend()
    sentences = ["One sentence.", "Two sentence."]
    filenames = ["sntnc0.wav", "sntnc1.wav"]

    m.chatterbox_read(sentences, "none", filenames, backend, 0.7, 0.4)

    assert [g[0] for g in backend.generated] == sentences
    for f in filenames:
        assert m.os.path.isfile(f)


def test_the_voice_sample_and_tuning_reach_the_backend():
    backend = FakeBackend()

    m.chatterbox_read(["One sentence."], "voice.mp3", ["sntnc0.wav"], backend, 0.7, 0.4)

    _, sample, exaggeration, cfg_weight = backend.generated[0]
    assert (sample, exaggeration, cfg_weight) == ("voice.mp3", 0.7, 0.4)
