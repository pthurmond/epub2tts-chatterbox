import numpy as np
import pytest

from epub2tts_chatterbox import epub2tts_chatterbox as m


class FailingBackend:
    """Backend whose generate() always fails, as MPS does when it runs out of memory."""

    name = "failing"
    sample_rate = 24000

    def generate(self, text, sample, exaggeration, cfg_weight):
        raise RuntimeError("MPS backend out of memory")

    def release_memory(self):
        pass


class WorkingBackend:
    name = "working"
    sample_rate = 24000

    def __init__(self):
        self.generated = []

    def generate(self, text, sample, exaggeration, cfg_weight):
        self.generated.append(text)
        return np.zeros(240, dtype=np.float32)

    def release_memory(self):
        pass


@pytest.fixture(autouse=True)
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_a_sentence_that_never_succeeds_raises():
    """Giving up silently left no audio file, and the caller then exited with status 0.

    A whole multi-hour run would end reporting success.
    """
    with pytest.raises(RuntimeError):
        m.chatterbox_read(["This sentence cannot be generated."], "none",
                          ["sntnc0.wav"], FailingBackend(), 0.7, 0.4)


def test_the_error_identifies_the_sentence():
    with pytest.raises(RuntimeError, match="cannot be generated"):
        m.chatterbox_read(["This sentence cannot be generated."], "none",
                          ["sntnc0.wav"], FailingBackend(), 0.7, 0.4)


def test_working_sentences_are_unaffected():
    backend = WorkingBackend()
    sentences = ["One sentence.", "Two sentence."]

    m.chatterbox_read(sentences, "none", ["sntnc0.wav", "sntnc1.wav"], backend, 0.7, 0.4)

    assert backend.generated == sentences
