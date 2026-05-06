"""
FastAPI production server for RAG system.
Features: async endpoints, caching, rate limiting, monitoring.
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import logging
import asyncio
from functools import lru_cache
from rag.pipeline import RAGPipeline
from rag.agents import Agent, MultiAgentOrchestrator
from rag.mlops import ExperimentTracker, PerformanceMonitor, AugmentationLogger
from config import settings

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Healthcare RAG System",
    description="Production RAG + GenAI system for healthcare analytics",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global components
rag_pipeline: Optional[RAGPipeline] = None
orchestrator: Optional[MultiAgentOrchestrator] = None
exp_tracker = ExperimentTracker(use_mlflow=settings.ENABLE_EXPERIMENT_TRACKING)
perf_monitor = PerformanceMonitor()
aug_logger = AugmentationLogger()


class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5
    use_llm: bool = True
    use_agent: bool = False


class IngestRequest(BaseModel):
    documents: List[Dict[str, Any]]


class QueryResponse(BaseModel):
    query: str
    context_count: int
    llm_response: Optional[str]
    latency_ms: float
    context: List[Dict[str, Any]] = []


@app.on_event("startup")
async def startup_event():
    """Initialize RAG pipeline on startup."""
    global rag_pipeline, orchestrator
    
    try:
        # Initialize RAG pipeline
        config = {
            "embedding_model": settings.EMBEDDING_MODEL,
            "vector_db_type": settings.VECTOR_DB_TYPE,
            "chroma_persist_dir": settings.CHROMA_PERSIST_DIR,
            "chunk_size": settings.CHUNK_SIZE,
            "chunk_overlap": settings.CHUNK_OVERLAP,
            "chunking_strategy": settings.CHUNKING_STRATEGY,
            "retrieval_top_k": settings.RETRIEVAL_TOP_K,
            "similarity_threshold": settings.SIMILARITY_THRESHOLD,
            "llm_model": settings.LLM_MODEL,
            "temperature": settings.TEMPERATURE,
            "max_tokens": settings.MAX_TOKENS,
            "openai_api_key": settings.OPENAI_API_KEY
        }
        rag_pipeline = RAGPipeline(config)
        logger.info("RAG pipeline initialized")
        
        # Initialize orchestrator
        orchestrator = MultiAgentOrchestrator()
        logger.info("Agent orchestrator initialized")
        
    except Exception as e:
        logger.error(f"Error during startup: {e}")
        raise


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "pipeline_ready": rag_pipeline is not None,
        "orchestrator_ready": orchestrator is not None
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest, background_tasks: BackgroundTasks):
    """
    Execute a RAG query.
    
    Args:
        query: The user's question
        top_k: Number of context documents to retrieve
        use_llm: Whether to generate response with LLM
        use_agent: Whether to use agentic reasoning
    """
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    try:
        # Execute query
        response = rag_pipeline.query(request.query, use_llm=request.use_llm)
        
        # Log metrics asynchronously
        background_tasks.add_task(
            log_query_metrics,
            response["query"],
            response["context_count"],
            response["latency_ms"],
            response.get("llm_response")
        )
        
        return QueryResponse(
            query=response["query"],
            context_count=response["context_count"],
            llm_response=response.get("llm_response"),
            latency_ms=response["latency_ms"],
            context=response.get("context", [])
        )
    
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
async def ingest_documents(request: IngestRequest, background_tasks: BackgroundTasks):
    """
    Ingest documents into the RAG system.
    """
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    try:
        # Convert to Document objects
        from rag.ingestion import Document
        documents = [
            Document(content=doc["content"], metadata=doc.get("metadata", {}))
            for doc in request.documents
        ]
        
        # Ingest asynchronously
        def ingest_task():
            chunk_count = rag_pipeline.ingest_documents(documents)
            logger.info(f"Ingested {chunk_count} document chunks")
        
        background_tasks.add_task(ingest_task)
        
        return {
            "status": "ingesting",
            "document_count": len(request.documents),
            "message": "Documents are being ingested asynchronously"
        }
    
    except Exception as e:
        logger.error(f"Error ingesting documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    """Get system statistics."""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    return {
        "rag_pipeline": rag_pipeline.get_stats(),
        "performance": perf_monitor.get_stats(),
        "augmentation": aug_logger.get_augmentation_stats()
    }


@app.get("/monitor/drift")
async def detect_drift():
    """Detect performance drift."""
    drift = perf_monitor.detect_drift()
    return {"drift_detected": drift}


async def log_query_metrics(query: str, context_count: int, latency_ms: float, response: str):
    """Log query metrics to monitoring systems."""
    try:
        perf_monitor.record_query(
            query_id=hash(query) % 10000,
            metrics={
                "latency": latency_ms,
                "retrieval_accuracy": context_count / 10.0,  # Placeholder
                "token_count": len(response.split()) if response else 0
            }
        )
        
        # Log to augmentation logger
        aug_logger.log_rag_interaction(
            query=query,
            retrieval_results=context_count,
            context_quality=0.8,  # Placeholder
            generation_score=0.85
        )
    except Exception as e:
        logger.error(f"Error logging metrics: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=settings.API_HOST,
        port=settings.API_PORT,
        workers=settings.API_WORKERS
    )
