import pytest
from mutagen import mp4

from epub2tts_chatterbox import epub2tts_chatterbox as m

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64


class FakeM4B(dict):
    """Stands in for mutagen.mp4.MP4 so no real container is needed."""

    saved = False

    def save(self):
        self.saved = True


@pytest.fixture
def fake_m4b(monkeypatch):
    box = FakeM4B()
    monkeypatch.setattr(m.mp4, "MP4", lambda path: box)
    return box


def test_a_png_cover_is_tagged_as_png(tmp_path, fake_m4b):
    """mutagen defaults MP4Cover to JPEG, so PNG art was mislabelled.

    The epub export writes a .png and the README tells you to pass it, so the
    default path always got this wrong. Strict players show no artwork.
    """
    img = tmp_path / "cover.png"
    img.write_bytes(PNG)

    m.add_cover(str(img), "book.m4b")

    assert fake_m4b["covr"][0].imageformat == mp4.MP4Cover.FORMAT_PNG


def test_a_jpeg_cover_is_tagged_as_jpeg(tmp_path, fake_m4b):
    img = tmp_path / "cover.jpg"
    img.write_bytes(JPEG)

    m.add_cover(str(img), "book.m4b")

    assert fake_m4b["covr"][0].imageformat == mp4.MP4Cover.FORMAT_JPEG


def test_the_format_follows_the_bytes_not_the_extension(tmp_path, fake_m4b):
    """A PNG saved as .jpg is still a PNG."""
    img = tmp_path / "mislabelled.jpg"
    img.write_bytes(PNG)

    m.add_cover(str(img), "book.m4b")

    assert fake_m4b["covr"][0].imageformat == mp4.MP4Cover.FORMAT_PNG


def test_the_image_data_is_stored_unchanged(tmp_path, fake_m4b):
    img = tmp_path / "cover.png"
    img.write_bytes(PNG)

    m.add_cover(str(img), "book.m4b")

    assert bytes(fake_m4b["covr"][0]) == PNG
    assert fake_m4b.saved


def test_a_missing_cover_is_reported_and_not_fatal(tmp_path, capsys, fake_m4b):
    m.add_cover(str(tmp_path / "nope.png"), "book.m4b")

    assert "not found" in capsys.readouterr().out
    assert "covr" not in fake_m4b


def test_no_cover_requested_does_nothing(fake_m4b):
    m.add_cover(None, "book.m4b")

    assert "covr" not in fake_m4b
