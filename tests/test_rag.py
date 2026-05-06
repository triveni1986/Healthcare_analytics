"""
Unit tests for RAG system components.
Run with: pytest tests/
"""

import pytest
from pathlib import Path
from rag.ingestion import Document, PDFIngester
from rag.chunking import FixedSizeChunking, SemanticChunking
from rag.embeddings import SentenceTransformerEmbedding
from rag.vector_db import ChromaVectorDB
from rag.pipeline import RAGPipeline


class TestIngestion:
    """Test document ingestion."""
    
    def test_document_creation(self):
        doc = Document(
            content="Sample healthcare text",
            metadata={"source": "test.pdf", "page": 1}
        )
        assert doc.content == "Sample healthcare text"
        assert doc.metadata["source"] == "test.pdf"
    
    def test_document_to_dict(self):
        doc = Document(content="Test", metadata={"page": 1})
        doc_dict = doc.to_dict()
        assert doc_dict["content"] == "Test"
        assert doc_dict["metadata"]["page"] == 1


class TestChunking:
    """Test chunking strategies."""
    
    def test_fixed_size_chunking(self):
        doc = Document(
            content="A" * 1000,  # 1000 character string
            metadata={"source": "test"}
        )
        chunker = FixedSizeChunking(chunk_size=256, overlap=32)
        chunks = chunker.chunk([doc])
        assert len(chunks) > 0
        assert all(len(c.content) <= 256 for c in chunks)
    
    def test_semantic_chunking(self):
        doc = Document(
            content="First paragraph.\n\nSecond paragraph.\n\nThird paragraph.",
            metadata={"source": "test"}
        )
        chunker = SemanticChunking(max_chunk_size=100)
        chunks = chunker.chunk([doc])
        assert len(chunks) > 0


class TestEmbeddings:
    """Test embedding models."""
    
    def test_sentence_transformer_embedding(self):
        model = SentenceTransformerEmbedding()
        embedding = model.embed_text("Sample text")
        assert isinstance(embedding, list)
        assert len(embedding) == model.get_embedding_dim()
    
    def test_batch_embedding(self):
        model = SentenceTransformerEmbedding()
        texts = ["Text 1", "Text 2", "Text 3"]
        embeddings = model.embed_batch(texts)
        assert len(embeddings) == 3
        assert all(len(e) == model.get_embedding_dim() for e in embeddings)


class TestVectorDB:
    """Test vector database operations."""
    
    def test_chroma_add_and_search(self):
        vdb = ChromaVectorDB(collection_name="test_collection")
        
        # Add documents
        docs = [
            {"id": "1", "content": "Diabetes treatment", "metadata": {"type": "treatment"}},
            {"id": "2", "content": "Hypertension management", "metadata": {"type": "treatment"}},
        ]
        embeddings = [[0.1] * 384, [0.2] * 384]  # Mock embeddings
        vdb.add(docs, embeddings)
        
        # Search
        results = vdb.search([0.15] * 384, top_k=2)
        assert len(results) <= 2
    
    def test_chroma_collection_info(self):
        vdb = ChromaVectorDB(collection_name="test_info")
        info = vdb.get_collection_info()
        assert "collection_name" in info


class TestRAGPipeline:
    """Test RAG pipeline."""
    
    def test_pipeline_initialization(self):
        config = {
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "vector_db_type": "chroma",
            "chunk_size": 512,
            "chunking_strategy": "semantic"
        }
        pipeline = RAGPipeline(config)
        assert pipeline is not None
    
    def test_pipeline_ingest(self):
        config = {
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "vector_db_type": "chroma",
            "chunk_size": 512,
            "chunking_strategy": "semantic"
        }
        pipeline = RAGPipeline(config)
        
        doc = Document(
            content="Healthcare content for testing.",
            metadata={"source": "test.pdf"}
        )
        chunk_count = pipeline.ingest_documents([doc])
        assert chunk_count > 0
    
    def test_pipeline_retrieve(self):
        config = {
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "vector_db_type": "chroma",
            "chunk_size": 512,
            "chunking_strategy": "semantic",
            "retrieval_top_k": 3
        }
        pipeline = RAGPipeline(config)
        
        doc = Document(
            content="Diabetes is a metabolic disease requiring treatment.",
            metadata={"source": "test.pdf"}
        )
        pipeline.ingest_documents([doc])
        
        results = pipeline.retrieve("What is diabetes?", top_k=1)
        assert isinstance(results, list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
