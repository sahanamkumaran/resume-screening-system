import numpy as np
import pytest

from resume_screener import embeddings


class FakeTokenizer:
    def tokenize(self, text):
        return text.split()


class FakeModel:
    max_seq_length = 4
    tokenizer = FakeTokenizer()

    def __init__(self, broken=False):
        self.broken = broken

    def encode(self, chunks, **kwargs):
        if self.broken:
            return np.full((len(chunks), 2), np.nan)
        return np.array(
            [[1.0, 0.0] if c.startswith("a") else [0.0, 1.0] for c in chunks]
        )


def use_model(monkeypatch, model):
    monkeypatch.setattr(embeddings, "load_embedding_model", lambda name: model)


def test_short_text_is_one_chunk():
    assert embeddings.split_into_chunks("a  b\nc") == ["a b c"]


def test_chunks_overlap():
    text = " ".join(str(i) for i in range(10))
    chunks = embeddings.split_into_chunks(text, chunk_words=4, overlap=1)
    assert chunks == ["0 1 2 3", "3 4 5 6", "6 7 8 9"]


@pytest.mark.parametrize("overlap", [-1, 4])
def test_invalid_overlap_is_rejected(overlap):
    with pytest.raises(ValueError):
        embeddings.split_into_chunks("text", chunk_words=4, overlap=overlap)


def test_single_string_is_rejected():
    with pytest.raises(TypeError):
        embeddings.generate_embeddings("resume")


@pytest.mark.parametrize("texts", [[], ["   "]])
def test_empty_input_is_rejected(texts):
    with pytest.raises(ValueError):
        embeddings.generate_embeddings(texts)


def test_long_text_is_split_weighted_and_normalized(monkeypatch):
    use_model(monkeypatch, FakeModel())
    result = embeddings.generate_embeddings(["a b b", "b"])
    expected = np.array([[1 / np.sqrt(5), 2 / np.sqrt(5)], [0.0, 1.0]])
    np.testing.assert_allclose(result, expected)


def test_invalid_values_are_rejected(monkeypatch):
    use_model(monkeypatch, FakeModel(broken=True))
    with pytest.raises(embeddings.EmbeddingError):
        embeddings.generate_embeddings(["a"])


def test_model_load_failure_is_wrapped(monkeypatch):
    def fail(name):
        raise OSError("offline")

    monkeypatch.setattr(embeddings, "SentenceTransformer", fail)
    with pytest.raises(embeddings.EmbeddingError):
        embeddings.load_embedding_model("missing-model")
