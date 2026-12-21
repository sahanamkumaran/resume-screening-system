import pytest

from resume_screener import pdf_parser


class FakePage:
    def __init__(self, text):
        self.text = text

    def extract_text(self, *args, **kwargs):
        return self.text


def fake_reader(monkeypatch, text="", encrypted=False):
    class FakeReader:
        def __init__(self, *args, **kwargs):
            self.is_encrypted = encrypted
            self.pages = [FakePage(text)]

    monkeypatch.setattr(pdf_parser, "PdfReader", FakeReader)


def test_invalid_pdf_is_rejected():
    with pytest.raises(ValueError):
        pdf_parser.extract_text_from_pdf(b"not a pdf")


def test_encrypted_pdf_is_rejected(monkeypatch):
    fake_reader(monkeypatch, encrypted=True)
    with pytest.raises(ValueError, match="Encrypted"):
        pdf_parser.extract_text_from_pdf(b"data")


def test_pdf_without_text_is_rejected(monkeypatch):
    fake_reader(monkeypatch, text="")
    with pytest.raises(ValueError, match="No readable text"):
        pdf_parser.extract_text_from_pdf(b"data")


def test_text_is_extracted(monkeypatch):
    fake_reader(monkeypatch, text="Python developer")
    assert "python" in pdf_parser.extract_text_from_pdf(b"data").lower()
