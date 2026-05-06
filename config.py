"""
Config module for RAG system.
Loads environment variables and provides centralized configuration.
"""
from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # API Keys
    OPENAI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    COHERE_API_KEY: str = ""
    
    # LLM Config
    LLM_MODEL: str = "gpt-4"  # or "claude-3-opus", "command"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Vector DB
    VECTOR_DB_TYPE: str = "chroma"  # "chroma", "pinecone", "weaviate"
    CHROMA_PERSIST_DIR: str = "data/vector_store"
    PINECONE_API_KEY: str = ""
    PINECONE_ENVIRONMENT: str = ""
    PINECONE_INDEX_NAME: str = "healthcare-rag"
    
    # Chunking
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64
    CHUNKING_STRATEGY: str = "semantic"  # "fixed", "semantic", "recursive"
    
    # Retrieval
    RETRIEVAL_TOP_K: int = 5
    SIMILARITY_THRESHOLD: float = 0.5
    
    # RAG
    CONTEXT_WINDOW: int = 4096
    TEMPERATURE: float = 0.7
    MAX_TOKENS: int = 1024
    
    # MLOps
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"
    WANDB_PROJECT: str = "healthcare-rag"
    ENABLE_EXPERIMENT_TRACKING: bool = True
    
    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_WORKERS: int = 4
    ENABLE_DOCS: bool = True
    
    # Monitoring
    ENABLE_PROMETHEUS: bool = True
    PROMETHEUS_PORT: int = 8001
    
    # Database
    DATABASE_URL: str = "sqlite:///./rag_system.db"
    
    # Paths
    DATA_DIR: Path = Path("data")
    LOGS_DIR: Path = Path("logs")
    MODELS_DIR: Path = Path("models")
    
    model_config = {"env_file": ".env", "case_sensitive": True}


settings = Settings()

# Create directories
settings.DATA_DIR.mkdir(exist_ok=True)
settings.LOGS_DIR.mkdir(exist_ok=True)
settings.MODELS_DIR.mkdir(exist_ok=True)
