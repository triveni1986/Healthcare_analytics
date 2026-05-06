"""
Embedding generation and caching.
Supports: Sentence Transformers (local), OpenAI, Cohere.
"""
import logging
from typing import List, Optional
import numpy as np
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class EmbeddingModel(ABC):
    """Abstract base class for embedding models."""
    
    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        """Embed a single text."""
        pass
    
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts."""
        pass
    
    @abstractmethod
    def get_embedding_dim(self) -> int:
        """Get embedding dimension."""
        pass


class SentenceTransformerEmbedding(EmbeddingModel):
    """Local embedding using Sentence Transformers."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            try:
                self.dim = self.model.get_embedding_dimension()
            except AttributeError:
                self.dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"Loaded embedding model: {model_name} (dim={self.dim})")
        except Exception as e:
            logger.error(f"Error loading embedding model: {e}")
            raise
    
    def embed_text(self, text: str) -> List[float]:
        """Embed single text."""
        try:
            embedding = self.model.encode(text, convert_to_tensor=False)
            return embedding.tolist() if hasattr(embedding, 'tolist') else embedding
        except Exception as e:
            logger.error(f"Error embedding text: {e}")
            return [0.0] * self.dim
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed batch of texts."""
        try:
            embeddings = self.model.encode(texts, convert_to_tensor=False)
            return [e.tolist() if hasattr(e, 'tolist') else e for e in embeddings]
        except Exception as e:
            logger.error(f"Error embedding batch: {e}")
            return [[0.0] * self.dim for _ in texts]
    
    def get_embedding_dim(self) -> int:
        return self.dim


class OpenAIEmbedding(EmbeddingModel):
    """OpenAI embedding API."""
    
    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key)
            self.model = model
            self.dim = 1536 if "3-small" in model else 3072
            logger.info(f"Initialized OpenAI embedding: {model}")
        except Exception as e:
            logger.error(f"Error initializing OpenAI: {e}")
            raise
    
    def embed_text(self, text: str) -> List[float]:
        try:
            response = self.client.embeddings.create(input=text, model=self.model)
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Error embedding text: {e}")
            return [0.0] * self.dim
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        try:
            response = self.client.embeddings.create(input=texts, model=self.model)
            return [item.embedding for item in response.data]
        except Exception as e:
            logger.error(f"Error embedding batch: {e}")
            return [[0.0] * self.dim for _ in texts]
    
    def get_embedding_dim(self) -> int:
        return self.dim


class EmbeddingCache:
    """Cache embeddings to avoid recomputation."""
    
    def __init__(self, cache_size: int = 10000):
        self.cache = {}
        self.cache_size = cache_size
    
    def get(self, text: str) -> Optional[List[float]]:
        return self.cache.get(text)
    
    def set(self, text: str, embedding: List[float]):
        if len(self.cache) < self.cache_size:
            self.cache[text] = embedding
    
    def clear(self):
        self.cache.clear()


def get_embedding_model(model_type: str = "sentence-transformers", **kwargs) -> EmbeddingModel:
    """Factory function to get embedding model."""
    if model_type == "sentence-transformers":
        return SentenceTransformerEmbedding(**kwargs)
    elif model_type == "openai":
        return OpenAIEmbedding(**kwargs)
    else:
        raise ValueError(f"Unknown embedding model type: {model_type}")
