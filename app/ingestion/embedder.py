from functools import lru_cache
from sentence_transformers import SentenceTransformer
from loguru import logger
from app.config import settings


@lru_cache(maxsize=None)
def _load_model(model_name: str) -> SentenceTransformer:
    logger.info(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)
    logger.info("Embedding model loaded")
    return model


def get_model() -> SentenceTransformer:
    return _load_model(settings.embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_model()
    # bge-base-en-v1.5 requires query prefix at search time. Document encoding needs no prefix.
    # If changing embedding model, review this prefix.
    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    # bge-base-en-v1.5 requires query prefix at search time. Document encoding needs no prefix.
    # If changing embedding model, review this prefix.
    model = get_model()
    prefixed = "Represent this sentence for searching relevant passages: " + query
    vector = model.encode(
        [prefixed],
        batch_size=1,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return vector[0].tolist()