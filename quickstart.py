"""
Quick start script for RAG system.
Demonstrates ingestion, retrieval, generation, and agentic reasoning.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Add project to path
sys.path.insert(0, str(Path.cwd()))

from rag.ingestion import Document
from rag.pipeline import RAGPipeline
from rag.agents import Agent, Tool
from rag.mlops import ExperimentTracker, PerformanceMonitor


def main():
    print("=" * 60)
    print("Healthcare RAG System - Quick Start")
    print("=" * 60)
    
    # Step 1: Initialize Pipeline
    print("\n[1/5] Initializing RAG Pipeline...")
    config = {
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "vector_db_type": "chroma",
        "chroma_persist_dir": "data/vector_store",
        "chunk_size": 512,
        "chunk_overlap": 64,
        "chunking_strategy": "semantic",
        "retrieval_top_k": 5,
        "similarity_threshold": 0.5,
        "llm_model": "gpt-4",
        "temperature": 0.7,
        "max_tokens": 1024,
        "openai_api_key": os.getenv("OPENAI_API_KEY", "")
    }
    pipeline = RAGPipeline(config)
    print("✓ RAG pipeline initialized")
    
    # Step 2: Create Sample Documents
    print("\n[2/5] Creating sample healthcare documents...")
    documents = [
        Document(
            content="Diabetes treatment includes insulin therapy, oral medications like metformin, and lifestyle changes.",
            metadata={"source": "medical_guide.pdf", "page": 1, "type": "treatment"}
        ),
        Document(
            content="Hypertension is managed with ACE inhibitors, beta-blockers, and dietary sodium reduction.",
            metadata={"source": "clinical_protocol.pdf", "page": 2, "type": "treatment"}
        ),
        Document(
            content="Cardiovascular disease prevention includes statins, antiplatelet therapy, and cardiac rehabilitation.",
            metadata={"source": "cardiology_guide.pdf", "page": 3, "type": "prevention"}
        ),
    ]
    chunk_count = pipeline.ingest_documents(documents)
    print(f"✓ Ingested {chunk_count} document chunks")
    
    # Step 3: Test Retrieval
    print("\n[3/5] Testing semantic retrieval...")
    query = "What are treatment options for diabetes?"
    results = pipeline.retrieve(query, top_k=3)
    print(f"✓ Retrieved {len(results)} relevant documents")
    for i, result in enumerate(results, 1):
        print(f"  [{i}] {result['metadata'].get('source', 'Unknown')} - {result['content'][:60]}...")
    
    # Step 4: Full RAG Query
    print("\n[4/5] Running full RAG query...")
    response = pipeline.query(query, use_llm=False)
    print(f"✓ Query latency: {response['latency_ms']:.2f}ms")
    print(f"✓ Context documents used: {response['context_count']}")
    
    if config["openai_api_key"]:
        response_with_llm = pipeline.query(query, use_llm=True)
        print(f"✓ LLM Response: {response_with_llm.get('llm_response', 'N/A')[:100]}...")
    else:
        print("⚠️  LLM generation skipped (no OPENAI_API_KEY)")
    
    # Step 5: Agentic Reasoning
    print("\n[5/5] Running agentic reasoning...")
    
    def search_docs(query: str) -> str:
        results = pipeline.retrieve(query, top_k=3)
        return f"Found {len(results)} documents relevant to: {query}"
    
    agent = Agent("HealthcareAssistant")
    agent.register_tool(Tool(
        name="search_documents",
        description="Search healthcare documents",
        func=search_docs,
        input_schema={"query": "str"}
    ))
    
    agent_result = agent.run("What are the main treatment approaches mentioned?")
    print(f"✓ Agent iterations: {agent_result['iterations']}")
    print(f"✓ Agent response: {agent_result['final_answer'][:100]}...")
    
    print("\n" + "=" * 60)
    print("✓ Quick start completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Start FastAPI server: python -m uvicorn api.server:app")
    print("  2. Run Jupyter notebook: jupyter notebook notebooks/demo.ipynb")
    print("  3. Deploy with Docker: docker-compose up")


if __name__ == "__main__":
    main()
