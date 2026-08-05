import zipfile

import pytest

from epub2tts_chatterbox.epub_export import get_epub_cover

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64

CONTAINER = """<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>"""

OPF = """<?xml version="1.0"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">{metadata}</metadata>
  <manifest>{manifest}</manifest>
</package>"""


def make_epub(path, metadata="", manifest="", images=("OEBPS/image/Cover.png",)):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("META-INF/container.xml", CONTAINER)
        z.writestr("OEBPS/content.opf", OPF.format(metadata=metadata, manifest=manifest))
        for img in images:
            z.writestr(img, PNG)
    return str(path)


def test_epub3_cover_image_property(tmp_path):
    """The EPUB 3 way: an item marked properties="cover-image"."""
    p = make_epub(
        tmp_path / "b.epub",
        manifest='<item id="c" href="image/Cover.png" media-type="image/png" '
                 'properties="cover-image"/>',
    )
    assert get_epub_cover(p).read() == PNG


def test_epub2_meta_pointing_at_a_manifest_id(tmp_path):
    """The EPUB 2 way: <meta name="cover" content="<item id>"/>."""
    p = make_epub(
        tmp_path / "b.epub",
        metadata='<meta name="cover" content="cover-img"/>',
        manifest='<item id="cover-img" href="image/Cover.png" media-type="image/png"/>',
    )
    assert get_epub_cover(p).read() == PNG


def test_epub2_meta_holding_a_filename_instead_of_an_id(tmp_path):
    """Real epubs put the href in content= where the spec wants an item id.

    Previously the id lookup failed and detection gave up entirely.
    """
    p = make_epub(
        tmp_path / "b.epub",
        metadata='<meta name="cover" content="image/Cover.png"/>',
        manifest='<item id="whatever" href="image/Cover.png" media-type="image/png"/>',
    )
    assert get_epub_cover(p).read() == PNG


def test_falls_back_to_a_manifest_image_named_cover(tmp_path):
    """Some epubs declare neither convention but still ship a cover image."""
    p = make_epub(
        tmp_path / "b.epub",
        manifest='<item id="Cover.png" href="image/Cover.png" media-type="image/png"/>'
                 '<item id="fig1" href="image/fig1.png" media-type="image/png"/>',
        images=("OEBPS/image/Cover.png", "OEBPS/image/fig1.png"),
    )
    assert get_epub_cover(p).read() == PNG


def test_a_cover_xhtml_is_not_mistaken_for_the_image(tmp_path):
    """'cover' also appears on the cover *page*, which is not an image."""
    p = make_epub(
        tmp_path / "b.epub",
        manifest='<item id="cover" href="Text/cover.xhtml" media-type="application/xhtml+xml"/>'
                 '<item id="img1" href="image/Cover.png" media-type="image/png"/>',
    )
    assert get_epub_cover(p).read() == PNG


def test_no_cover_returns_none(tmp_path):
    p = make_epub(
        tmp_path / "b.epub",
        manifest='<item id="fig1" href="image/fig1.png" media-type="image/png"/>',
        images=("OEBPS/image/fig1.png",),
    )
    assert get_epub_cover(p) is None


def test_a_broken_epub_returns_none(tmp_path):
    p = tmp_path / "broken.epub"
    p.write_bytes(b"not a zip")
    assert get_epub_cover(str(p)) is None
