# Healthcare Analytics RAG + GenAI System

A production-grade **Retrieval-Augmented Generation (RAG)** system with **Agentic AI**, **MLOps**, and **Cloud-Ready Deployment** for healthcare data analysis and insights generation.

## 🏗 Architecture

### Core Components

```
┌─────────────────────────────────────────────────────┐
│           User Query / API Request                  │
└────────────┬────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────┐
│    FastAPI Server (Async, Rate-Limited, Cached)    │
└────────────┬────────────────────────────────────────┘
             │
      ┌──────┴──────┬────────────┐
      ▼             ▼            ▼
   ┌─────────┐  ┌────────┐  ┌─────────┐
   │ RAG     │  │ Agents │  │Monitor  │
   │Pipeline │  │(ReAct) │  │(MLOps)  │
   └────┬────┘  └────────┘  └─────────┘
        │
    ┌───┴───────────┐
    ▼               ▼
┌──────────┐   ┌──────────────┐
│Retrieve  │   │  Generate    │
│(Semantic)│   │  (LLM)       │
└────┬─────┘   └──────────────┘
     │
 ┌───┴─────────────┬────────────┐
 ▼                 ▼            ▼
┌──────────┐  ┌──────────┐  ┌──────────┐
│Vector DB │  │Embedding │  │Metadata  │
│(Chroma)  │  │Model     │  │Store     │
└──────────┘  └──────────┘  └──────────┘
```

### Data Flow: End-to-End

1. **Ingestion**: Extract text/tables from PDFs, APIs, databases
2. **Chunking**: Intelligent chunking (semantic, recursive, sliding-window)
3. **Embedding**: Generate embeddings (local or API-based)
4. **Storage**: Index in vector DB for fast retrieval
5. **Retrieval**: Semantic search to find relevant context
6. **Generation**: LLM generates response with context
7. **Agentic Reasoning**: Multi-step tool use and planning
8. **Monitoring**: Track performance, detect drift, log experiments

## 🚀 Quick Start

### 1. Setup Environment

```powershell
# Create virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Environment Variables

```powershell
# Copy example and update with your API keys
Copy-Item .env.example .env

# Edit .env with your OpenAI/Anthropic API keys, etc.
```

### 3. Ingest Documents

```powershell
# From Python
from rag.ingestion import PDFIngester
from rag.pipeline import RAGPipeline

# Ingest PDF
docs = PDFIngester.ingest_pdf("path/to/document.pdf", extract_tables=True)

# Initialize pipeline and ingest
config = {
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "vector_db_type": "chroma",
    "chunk_size": 512,
    "chunking_strategy": "semantic"
}
pipeline = RAGPipeline(config)
chunks = pipeline.ingest_documents(docs)
print(f"Ingested {chunks} document chunks")
```

### 4. Query the System

```powershell
# Simple retrieval + context
results = pipeline.retrieve("What are the treatment options?", top_k=5)

# Full RAG with LLM generation
response = pipeline.query("What are the treatment options?", use_llm=True)
print(response["llm_response"])

# Agentic reasoning (multi-step)
from rag.agents import Agent, Tool

agent = Agent("HealthcareAssistant")
# Register custom tools...
result = agent.run("What treatments are recommended for patient condition X?")
```

## 🌐 API Server

### Start FastAPI Server

```powershell
# Using uvicorn directly
python -m uvicorn api.server:app --reload --host 0.0.0.0 --port 8000

# Or with gunicorn for production
gunicorn -w 4 -k uvicorn.workers.UvicornWorker api.server:app
```

### API Endpoints

#### Health Check
```bash
GET /health
```

#### Query RAG System
```bash
POST /query
{
  "query": "What are the treatment options for diabetes?",
  "top_k": 5,
  "use_llm": true,
  "use_agent": false
}

Response:
{
  "query": "...",
  "context_count": 5,
  "llm_response": "...",
  "latency_ms": 1234.5,
  "context": [...]
}
```

#### Ingest Documents
```bash
POST /ingest
{
  "documents": [
    {
      "content": "Patient case study...",
      "metadata": {"source": "pdf", "page": 1}
    }
  ]
}
```

#### Get System Statistics
```bash
GET /stats

Returns:
{
  "rag_pipeline": {...},
  "performance": {...},
  "augmentation": {...}
}
```

#### Detect Performance Drift
```bash
GET /monitor/drift

Returns drift detected across metrics
```

## 📦 Docker Deployment

### Single Container

```powershell
# Build image
docker build -t healthcare-rag:latest .

# Run container
docker run -p 8000:8000 -e OPENAI_API_KEY=sk-... healthcare-rag:latest
```

### Docker Compose (with Chroma)

```powershell
# Start all services
docker-compose up -d

# Check logs
docker-compose logs -f rag-api

# Stop services
docker-compose down
```

## 🔧 Advanced Configuration

### Chunking Strategies

```python
from rag.chunking import get_chunking_strategy

# Fixed-size chunking
chunker = get_chunking_strategy("fixed", chunk_size=512, overlap=64)

# Semantic chunking (paragraph-aware)
chunker = get_chunking_strategy("semantic", max_chunk_size=512)

# Recursive chunking (context-preserving)
chunker = get_chunking_strategy("recursive", chunk_size=512, overlap=64)
```

### Embedding Models

```python
from rag.embeddings import get_embedding_model

# Local Sentence Transformers (free)
embedder = get_embedding_model("sentence-transformers", 
    model_name="sentence-transformers/all-MiniLM-L6-v2")

# OpenAI embeddings (paid, higher quality)
embedder = get_embedding_model("openai", api_key="sk-...", 
    model="text-embedding-3-small")
```

### Vector Databases

```python
from rag.vector_db import get_vector_db

# Chroma (local, persistent)
vdb = get_vector_db("chroma", persist_dir="data/vector_store")

# Pinecone (cloud, serverless)
vdb = get_vector_db("pinecone", api_key="...", environment="...", 
    index_name="healthcare")
```

### Agentic AI (ReAct Pattern)

```python
from rag.agents import Agent, Tool

# Create agent
agent = Agent("HealthcareAssistant")

# Register tools
search_tool = Tool(
    name="search_medical_database",
    description="Search medical literature database",
    func=search_fn,
    input_schema={"query": str}
)
agent.register_tool(search_tool)

# Run agent with reasoning
result = agent.run("Recommend treatment for patient with condition X")
print(result["final_answer"])
```

## 📊 MLOps & Monitoring

### Experiment Tracking

```python
from rag.mlops import ExperimentTracker

tracker = ExperimentTracker(use_mlflow=True, use_wandb=True)

# Start experiment
exp_id = tracker.start_experiment("RAG_v1", {"chunk_size": 512})

# Log metrics
tracker.log_metric(exp_id, "retrieval_accuracy", 0.87)
tracker.log_metric(exp_id, "generation_quality", 0.92)

# End experiment
tracker.end_experiment(exp_id, "completed")
```

### Performance Monitoring

```python
from rag.mlops import PerformanceMonitor

monitor = PerformanceMonitor()

# Record query metrics
monitor.record_query("q1", {
    "latency": 234.5,
    "retrieval_accuracy": 0.87,
    "generation_quality": 0.92
})

# Get statistics
stats = monitor.get_stats()
print(stats)

# Detect drift
drift = monitor.detect_drift(threshold=0.2)
```

### Model Registry

```python
from rag.mlops import ModelRegistry

registry = ModelRegistry()

# Register model
registry.register_model(
    name="healthcare-rag",
    version="1.0.0",
    metadata={"chunk_size": 512, "embedding_model": "all-MiniLM-L6-v2"},
    model_path="models/rag_v1.pkl"
)

# List models
models = registry.list_models()
```

## 📈 Evaluation & Benchmarks

### Retrieval Metrics
- **Precision@K**: % of top-K results that are relevant
- **Recall@K**: % of relevant documents in top-K
- **NDCG**: Normalized discounted cumulative gain
- **MRR**: Mean reciprocal rank

### Generation Metrics
- **BLEU Score**: Overlap with reference responses
- **ROUGE Score**: Recall-oriented understudy for gisting evaluation
- **Semantic Similarity**: Cosine similarity with ground truth
- **Human Evaluation**: Quality, factuality, relevance scores

### Cost Optimization
- **Token efficiency**: Minimize token usage in prompts
- **Latency**: Optimize retrieval + generation speed
- **Cost per query**: Track API costs over time

## 🔐 Security & Compliance

### Best Practices

- ✅ Store API keys in `.env` (never in code)
- ✅ Implement rate limiting on API endpoints
- ✅ Validate input queries for injection attacks
- ✅ Log all interactions for audit trails
- ✅ Encrypt sensitive data at rest and in transit
- ✅ Implement RBAC for access control
- ✅ Regular security audits and penetration testing

## 🌍 Cloud Deployment

### AWS (ECR + ECS)

```bash
# Build and push to ECR
aws ecr get-login-password | docker login --username AWS --password-stdin <ecr-uri>
docker build -t healthcare-rag:latest .
docker tag healthcare-rag:latest <ecr-uri>/healthcare-rag:latest
docker push <ecr-uri>/healthcare-rag:latest

# Deploy to ECS (see CloudFormation templates)
```

### Google Cloud (Cloud Run)

```bash
# Deploy to Cloud Run
gcloud run deploy healthcare-rag \
  --image gcr.io/<project>/healthcare-rag:latest \
  --memory 4Gi \
  --set-env-vars OPENAI_API_KEY=sk-...
```

### Azure (Container Instances)

```bash
# Deploy to ACI
az container create \
  --resource-group mygroup \
  --name healthcare-rag \
  --image myregistry.azurecr.io/healthcare-rag:latest \
  --cpu 2 --memory 4
```

## 📚 File Structure

```
healthcare_analytics/
├── rag/                          # Core RAG system
│   ├── __init__.py
│   ├── ingestion.py             # PDF/API/DB ingestors
│   ├── chunking.py              # Chunking strategies
│   ├── embeddings.py            # Embedding models
│   ├── vector_db.py             # Vector DB abstraction
│   ├── pipeline.py              # RAG orchestration
│   ├── agents.py                # Agentic AI (ReAct)
│   └── mlops.py                 # MLOps & monitoring
├── api/                          # FastAPI server
│   ├── __init__.py
│   └── server.py                # REST endpoints
├── data/                         # Data directory
│   ├── raw/                     # Raw PDFs
│   └── vector_store/            # Chroma persistence
├── models/                       # Trained models
├── notebooks/                    # Jupyter demos
├── config.py                     # Configuration
├── requirements.txt              # Dependencies
├── Dockerfile                    # Container image
├── docker-compose.yml            # Multi-container setup
├── .env.example                  # Environment template
└── README.md                     # This file
```

## 🧪 Testing

```bash
# Run unit tests
pytest tests/

# Run with coverage
pytest --cov=rag tests/

# Integration tests
pytest tests/integration/ -v
```

## 📖 References

- **LangChain**: https://langchain.com
- **RAG Best Practices**: https://docs.llamaindex.ai
- **Vector Databases**: https://www.pinecone.io, https://www.weaviate.io
- **Healthcare AI**: HIPAA compliance, data privacy
- **MLOps**: MLflow, Weights & Biases, DVC

## 📝 License

MIT License. See LICENSE file for details.

## 🤝 Contributing

Contributions welcome! Please see CONTRIBUTING.md for guidelines.

## 💬 Support

- Issues: GitHub Issues
- Discussions: GitHub Discussions
- Email: support@healthcarerag.io
