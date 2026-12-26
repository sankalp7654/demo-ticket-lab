"""Turn text into vectors, on your own CPU (no API key)."""
import logging
from functools import lru_cache

import numpy as np
import truststore

truststore.inject_into_ssl()                      # trust the same certificates as your browser (office Wi-Fi)
logging.getLogger("httpx2").setLevel(logging.WARNING)   # model downloads log every request: too noisy

DENSE_MODEL = "BAAI/bge-small-en-v1.5"            # 384 numbers, English
SPARSE_MODEL = "Qdrant/bm25"                      # keyword weights, not a neural network
MODEL_DIR = ".models"


@lru_cache(maxsize=4)                             # load each model once
def dense_model(name: str = DENSE_MODEL):
    from fastembed import TextEmbedding           # slow import, so do it lazily
    return TextEmbedding(name, cache_dir=MODEL_DIR)


@lru_cache(maxsize=1)
def sparse_model(name: str = SPARSE_MODEL):
    from fastembed import SparseTextEmbedding
    return SparseTextEmbedding(name, cache_dir=MODEL_DIR)


def embed_texts(texts: list[str], model: str = DENSE_MODEL) -> np.ndarray:
    return np.array(list(dense_model(model).passage_embed(texts)))


def embed_query(text: str, model: str = DENSE_MODEL) -> np.ndarray:
    return next(iter(dense_model(model).query_embed(text)))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
