"""
RAG pipeline: orchestrates retrieval + generation.
Includes: prompt templating, hallucination reduction, context management.
"""
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from rag.ingestion import Document
from rag.chunking import get_chunking_strategy
from rag.embeddings import get_embedding_model, EmbeddingCache
from rag.vector_db import get_vector_db

logger = logging.getLogger(__name__)


class RAGPipeline:
    """End-to-end RAG system."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Initialize components
        self.embedding_model = get_embedding_model(
            "sentence-transformers",
            model_name=config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
        )
        self.embedding_cache = EmbeddingCache()
        
        self.vector_db = get_vector_db(
            config.get("vector_db_type", "chroma"),
            persist_dir=config.get("chroma_persist_dir", "data/vector_store")
        )
        
        self.chunking_strategy = get_chunking_strategy(
            config.get("chunking_strategy", "semantic"),
            chunk_size=config.get("chunk_size", 512),
            overlap=config.get("chunk_overlap", 64)
        )
        
        logger.info("RAG Pipeline initialized")
    
    def ingest_documents(self, documents: List[Document]) -> int:
        """
        Ingest documents: chunk → embed → store.
        Returns number of chunks created.
        """
        # Chunk documents
        chunked_docs = self.chunking_strategy.chunk(documents)
        logger.info(f"Chunked {len(documents)} docs → {len(chunked_docs)} chunks")
        
        # Generate embeddings
        texts = [doc.content for doc in chunked_docs]
        embeddings = self.embedding_model.embed_batch(texts)
        logger.info(f"Generated {len(embeddings)} embeddings")
        
        # Prepare documents for storage
        docs_to_store = [
            {
                "id": f"doc_{i}_{int(datetime.now().timestamp() * 1000)}",
                "content": doc.content,
                "metadata": doc.metadata
            }
            for i, doc in enumerate(chunked_docs)
        ]
        
        # Store in vector DB
        self.vector_db.add(docs_to_store, embeddings)
        
        return len(chunked_docs)
    
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.
        """
        top_k = top_k or self.config.get("retrieval_top_k", 5)
        
        # Generate query embedding
        query_embedding = self.embedding_model.embed_text(query)
        
        # Search vector DB
        results = self.vector_db.search(query_embedding, top_k=top_k)
        
        # Filter by similarity threshold
        threshold = self.config.get("similarity_threshold", 0.5)
        filtered_results = [
            r for r in results 
            if 1 - r.get("distance", 1) >= threshold  # Convert distance to similarity
        ]
        
        logger.info(f"Retrieved {len(filtered_results)} relevant documents for query")
        return filtered_results
    
    def generate_prompt(self, query: str, context: List[Dict[str, Any]]) -> str:
        """
        Generate optimized prompt with context.
        Includes techniques to reduce hallucinations.
        """
        context_text = "\n\n".join([
            f"[Source: {r.get('metadata', {}).get('source', 'Unknown')} - Page {r.get('metadata', {}).get('page', 'N/A')}]\n{r['content']}"
            for r in context
        ])
        
        prompt = f"""You are a helpful healthcare analytics assistant. 
Answer the user's question based ONLY on the provided context. 
If the context does not contain enough information to answer, say "I don't have enough information in the provided documents to answer this question."
Do NOT make up information or provide facts not in the context.

Context:
{context_text}

Question: {query}

Answer:"""
        return prompt
    
    def query(self, query: str, use_llm: bool = False) -> Dict[str, Any]:
        """
        Full RAG query: retrieve + optionally generate with LLM.
        """
        start_time = datetime.now()
        
        # Retrieve context
        context = self.retrieve(query)
        
        # Generate prompt
        prompt = self.generate_prompt(query, context)
        
        response = {
            "query": query,
            "context_count": len(context),
            "context": context,
            "prompt": prompt,
            "llm_response": None,
            "latency_ms": (datetime.now() - start_time).total_seconds() * 1000
        }
        
        # Generate with LLM if requested
        if use_llm:
            llm_response = self._generate_with_llm(prompt)
            response["llm_response"] = llm_response
        
        return response
    
    def _generate_with_llm(self, prompt: str) -> str:
        """
        Generate response using LLM.
        Supports: OpenAI, Anthropic, Cohere.
        """
        try:
            from openai import OpenAI
            client = OpenAI(api_key=self.config.get("openai_api_key", ""))
            
            response = client.chat.completions.create(
                model=self.config.get("llm_model", "gpt-4"),
                messages=[{"role": "user", "content": prompt}],
                temperature=self.config.get("temperature", 0.7),
                max_tokens=self.config.get("max_tokens", 1024)
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error generating with LLM: {e}")
            return f"Error: {str(e)}"
    
    def get_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics."""
        return {
            "vector_db_info": self.vector_db.get_collection_info(),
            "embedding_dim": self.embedding_model.get_embedding_dim(),
            "config": self.config
        }
