"""Étape 2 : embeddings HuggingFace et base vectorielle ChromaDB."""
from __future__ import annotations

from functools import lru_cache

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from .config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


class SentenceTransformerEmbedding(EmbeddingFunction):
    """Fonction d'embedding branchée sur un modèle Sentence-Transformers."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model_name = model_name

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002
        model = get_model()
        vectors = model.encode(
            list(input),
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]

    @staticmethod
    def name() -> str:
        return "sentence-transformers"

    def get_config(self) -> dict:
        return {"model_name": self.model_name}

    @classmethod
    def build_from_config(cls, config: dict) -> "SentenceTransformerEmbedding":
        return cls(config.get("model_name", EMBEDDING_MODEL))


def client() -> chromadb.PersistentClient:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection(create: bool = True):
    return client().get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=SentenceTransformerEmbedding(),
        metadata={"hnsw:space": "cosine"},
    ) if create else client().get_collection(
        name=COLLECTION_NAME, embedding_function=SentenceTransformerEmbedding()
    )


def reset() -> None:
    try:
        client().delete_collection(COLLECTION_NAME)
    except Exception:
        pass
