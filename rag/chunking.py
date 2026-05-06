"""
Chunking strategies for document splitting.
Supports: fixed-size, semantic, recursive, sliding-window chunking.
"""
import logging
from typing import List
from rag.ingestion import Document

logger = logging.getLogger(__name__)


class ChunkingStrategy:
    """Base class for chunking strategies."""
    
    def chunk(self, documents: List[Document]) -> List[Document]:
        raise NotImplementedError


class FixedSizeChunking(ChunkingStrategy):
    """Split documents into fixed-size chunks with overlap."""
    
    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk(self, documents: List[Document]) -> List[Document]:
        chunked = []
        for doc in documents:
            text = doc.content
            stride = self.chunk_size - self.overlap
            
            for i in range(0, len(text), stride):
                chunk_text = text[i : i + self.chunk_size]
                if chunk_text.strip():
                    chunk_doc = Document(
                        content=chunk_text,
                        metadata={
                            **doc.metadata,
                            "chunk_index": i // stride,
                            "chunk_strategy": "fixed_size"
                        }
                    )
                    chunked.append(chunk_doc)
        
        logger.info(f"Fixed-size chunking: {len(documents)} → {len(chunked)} chunks")
        return chunked


class SemanticChunking(ChunkingStrategy):
    """Split documents based on semantic boundaries (sentences/paragraphs)."""
    
    def __init__(self, max_chunk_size: int = 512, chunk_size: int = None, overlap: int = None, **kwargs):
        # Accept multiple parameter names for compatibility
        self.max_chunk_size = chunk_size if chunk_size else max_chunk_size
    
    def chunk(self, documents: List[Document]) -> List[Document]:
        chunked = []
        for doc in documents:
            text = doc.content
            # Split on paragraph/sentence boundaries
            paragraphs = text.split('\n\n')
            current_chunk = ""
            chunk_idx = 0
            
            for paragraph in paragraphs:
                if len(current_chunk) + len(paragraph) < self.max_chunk_size:
                    current_chunk += paragraph + "\n\n"
                else:
                    if current_chunk.strip():
                        chunk_doc = Document(
                            content=current_chunk.strip(),
                            metadata={
                                **doc.metadata,
                                "chunk_index": chunk_idx,
                                "chunk_strategy": "semantic"
                            }
                        )
                        chunked.append(chunk_doc)
                        chunk_idx += 1
                    current_chunk = paragraph + "\n\n"
            
            if current_chunk.strip():
                chunk_doc = Document(
                    content=current_chunk.strip(),
                    metadata={
                        **doc.metadata,
                        "chunk_index": chunk_idx,
                        "chunk_strategy": "semantic"
                    }
                )
                chunked.append(chunk_doc)
        
        logger.info(f"Semantic chunking: {len(documents)} → {len(chunked)} chunks")
        return chunked


class RecursiveChunking(ChunkingStrategy):
    """Recursively split on delimiters to maintain context."""
    
    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.delimiters = ['\n\n', '\n', '. ', ' ']
    
    def chunk(self, documents: List[Document]) -> List[Document]:
        # Placeholder: Use LangChain's RecursiveCharacterTextSplitter in production
        chunked = []
        for doc in documents:
            # For now, use semantic chunking as fallback
            semantic = SemanticChunking(self.chunk_size)
            chunked.extend(semantic.chunk([doc]))
        
        logger.info(f"Recursive chunking: {len(documents)} → {len(chunked)} chunks")
        return chunked


def get_chunking_strategy(strategy: str, **kwargs) -> ChunkingStrategy:
    """Factory function to get chunking strategy."""
    strategies = {
        "fixed": FixedSizeChunking(**kwargs),
        "semantic": SemanticChunking(max_chunk_size=kwargs.get('chunk_size', 512)),
        "recursive": RecursiveChunking(**kwargs),
    }
    return strategies.get(strategy, SemanticChunking())
