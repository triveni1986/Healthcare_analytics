"""
Vector database abstraction layer.
Supports: Chroma (local), Pinecone, Weaviate (cloud).
"""
import logging
from typing import List, Dict, Any
from abc import ABC, abstractmethod
import numpy as np

logger = logging.getLogger(__name__)


class VectorDBBase(ABC):
    """Abstract base class for vector databases."""
    
    @abstractmethod
    def add(self, documents: List[Dict[str, Any]], embeddings: List[List[float]]):
        """Add documents with embeddings to vector DB."""
        pass
    
    @abstractmethod
    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents."""
        pass
    
    @abstractmethod
    def delete(self, ids: List[str]):
        """Delete documents by ID."""
        pass
    
    @abstractmethod
    def get_collection_info(self) -> Dict[str, Any]:
        """Get collection metadata."""
        pass


class ChromaVectorDB(VectorDBBase):
    """Local vector database using Chroma."""
    
    def __init__(self, collection_name: str = "healthcare", persist_dir: str = "data/vector_store"):
        try:
            import chromadb
            self.client = chromadb.PersistentClient(path=persist_dir)
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Initialized Chroma collection: {collection_name}")
        except Exception as e:
            logger.error(f"Error initializing Chroma: {e}")
            raise
    
    def add(self, documents: List[Dict[str, Any]], embeddings: List[List[float]]):
        """Add documents to Chroma."""
        try:
            ids = [doc.get("id", str(i)) for i, doc in enumerate(documents)]
            metadatas = [doc.get("metadata", {}) for doc in documents]
            contents = [doc.get("content", "") for doc in documents]
            
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=contents,
                metadatas=metadatas
            )
            logger.info(f"Added {len(documents)} documents to Chroma")
        except Exception as e:
            logger.error(f"Error adding documents to Chroma: {e}")
    
    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """Search Chroma."""
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            
            docs = []
            for i in range(len(results["ids"][0])):
                docs.append({
                    "id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i]
                })
            return docs
        except Exception as e:
            logger.error(f"Error searching Chroma: {e}")
            return []
    
    def delete(self, ids: List[str]):
        """Delete documents from Chroma."""
        try:
            self.collection.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} documents from Chroma")
        except Exception as e:
            logger.error(f"Error deleting from Chroma: {e}")
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get Chroma collection info."""
        try:
            count = self.collection.count()
            return {"collection_name": self.collection.name, "document_count": count}
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {}


class PineconeVectorDB(VectorDBBase):
    """Cloud vector database using Pinecone."""
    
    def __init__(self, api_key: str, environment: str, index_name: str = "healthcare"):
        try:
            from pinecone import Pinecone
            self.pc = Pinecone(api_key=api_key)
            self.index = self.pc.Index(index_name)
            logger.info(f"Initialized Pinecone index: {index_name}")
        except Exception as e:
            logger.error(f"Error initializing Pinecone: {e}")
            raise
    
    def add(self, documents: List[Dict[str, Any]], embeddings: List[List[float]]):
        """Add documents to Pinecone."""
        try:
            vectors_to_upsert = []
            for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
                vectors_to_upsert.append((
                    doc.get("id", str(i)),
                    embedding,
                    doc.get("metadata", {})
                ))
            self.index.upsert(vectors=vectors_to_upsert)
            logger.info(f"Added {len(documents)} documents to Pinecone")
        except Exception as e:
            logger.error(f"Error adding to Pinecone: {e}")
    
    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """Search Pinecone."""
        try:
            results = self.index.query(vector=query_embedding, top_k=top_k, include_metadata=True)
            docs = [
                {
                    "id": match["id"],
                    "content": match.get("metadata", {}).get("content", ""),
                    "metadata": match.get("metadata", {}),
                    "score": match["score"]
                }
                for match in results["matches"]
            ]
            return docs
        except Exception as e:
            logger.error(f"Error searching Pinecone: {e}")
            return []
    
    def delete(self, ids: List[str]):
        """Delete from Pinecone."""
        try:
            self.index.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} documents from Pinecone")
        except Exception as e:
            logger.error(f"Error deleting from Pinecone: {e}")
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get Pinecone index info."""
        try:
            stats = self.index.describe_index_stats()
            return {"dimension": stats.get("dimension"), "vector_count": stats.get("total_vector_count")}
        except Exception as e:
            logger.error(f"Error getting index info: {e}")
            return {}


def get_vector_db(db_type: str, **kwargs) -> VectorDBBase:
    """Factory function to get vector database."""
    if db_type == "chroma":
        return ChromaVectorDB(**kwargs)
    elif db_type == "pinecone":
        return PineconeVectorDB(**kwargs)
    else:
        raise ValueError(f"Unknown vector DB type: {db_type}")
