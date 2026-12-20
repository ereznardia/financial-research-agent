"""Shared fixtures. Offline tests use the real filing but no network."""

import hashlib

import pytest

from tools.document_qa import DocumentQA
from utils.chunker import build_chunks
from utils.config import Settings
from utils.filing_parser import parse_filing
from utils.index import FilingIndex, tokenize


class FakeEmbedder:
    """Bag-of-words vectors: deterministic and offline."""

    name = "fake"

    def documents(self, chunks):
        return [self.query(c.searchable_text) for c in chunks]

    def query(self, text):
        vector = [0.001] * 256
        for word in tokenize(text):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1.0
        return vector


@pytest.fixture(scope="session")
def blocks():
    return parse_filing(Settings().filing_path)


@pytest.fixture(scope="session")
def chunks(blocks):
    return build_chunks(blocks)


@pytest.fixture(scope="session")
def index(chunks):
    return FilingIndex(chunks, FakeEmbedder(), index_dir=None)


@pytest.fixture(scope="session")
def document_qa(index):
    return DocumentQA(index)
