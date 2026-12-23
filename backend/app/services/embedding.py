import logging
from typing import List, Sequence

import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)

# The model the default stance_min_relevance was calibrated on.
_STANCE_FLOOR_MODEL = "all-MiniLM-L6-v2"

# Lazy loaded module-level SentenceTransformer instance
_model = None

def get_embedding_model():
    """
    Retrieve or initialize the SentenceTransformer model.
    Loads the model once and caches it at the module level.
    """
    global _model
    if _model is None:
        logger.info(f"Initializing SentenceTransformer model: {settings.embedding_model_name}")
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(settings.embedding_model_name)
        except Exception as exc:
            logger.error(f"Failed to load SentenceTransformer model {settings.embedding_model_name}: {exc}")
            raise
        if settings.embedding_model_name.split("/")[-1] != _STANCE_FLOOR_MODEL and "stance_min_relevance" not in settings.model_fields_set:
            logger.warning("STANCE_MIN_RELEVANCE is still the %s default, but the embedding model is %s: "
                           "recalibrate it with eval/calibrate_nli.py", _STANCE_FLOOR_MODEL, settings.embedding_model_name)
    return _model

def embed_texts(texts: Sequence[str]) -> np.ndarray:
    """
    Normalized embeddings, one row per text (a dot product is a cosine similarity).
    Unlike generate_embedding it raises on failure: a zero vector would read as "unrelated".
    """
    return get_embedding_model().encode(list(texts), normalize_embeddings=True, show_progress_bar=False)


def generate_embedding(text: str) -> List[float]:
    """
    Generate a normalized embedding vector for the given text.
    Returns a zero vector of the configured dimension if the text is empty.
    """
    if not text or not text.strip():
        logger.warning("Empty text passed to generate_embedding. Returning zero vector.")
        return [0.0] * settings.embedding_dimension

    try:
        model = get_embedding_model()
        # normalize_embeddings=True ensures cosine similarity maps directly to a dot product
        embedding = model.encode(text, normalize_embeddings=True)
        return embedding.tolist()
    except Exception as exc:
        logger.error(f"Embedding generation failed: {exc}")
        # Return fallback zero vector to avoid crashing downstream pipeline
        return [0.0] * settings.embedding_dimension
