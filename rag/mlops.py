"""
MLOps & Observability: experiment tracking, monitoring, versioning.
Integrations: MLflow, Weights & Biases, Prometheus.
"""
import logging
import json
from typing import Dict, Any
from datetime import datetime
import hashlib

logger = logging.getLogger(__name__)


class ExperimentTracker:
    """Track experiments and model performance."""
    
    def __init__(self, use_mlflow: bool = False, use_wandb: bool = False):
        self.use_mlflow = use_mlflow
        self.use_wandb = use_wandb
        self.experiments = {}
        
        if use_mlflow:
            try:
                import mlflow
                self.mlflow = mlflow
                logger.info("MLflow enabled for experiment tracking")
            except ImportError:
                logger.warning("MLflow not installed")
        
        if use_wandb:
            try:
                import wandb
                self.wandb = wandb
                logger.info("Weights & Biases enabled for experiment tracking")
            except ImportError:
                logger.warning("Weights & Biases not installed")
    
    def start_experiment(self, name: str, params: Dict[str, Any]) -> str:
        """Start a new experiment."""
        exp_id = hashlib.md5(f"{name}_{datetime.now().isoformat()}".encode()).hexdigest()[:8]
        
        self.experiments[exp_id] = {
            "id": exp_id,
            "name": name,
            "params": params,
            "start_time": datetime.now().isoformat(),
            "metrics": {},
            "status": "running"
        }
        
        logger.info(f"Started experiment {exp_id}: {name}")
        return exp_id
    
    def log_metric(self, exp_id: str, metric_name: str, value: float, step: int = None):
        """Log a metric."""
        if exp_id not in self.experiments:
            logger.warning(f"Experiment {exp_id} not found")
            return
        
        if metric_name not in self.experiments[exp_id]["metrics"]:
            self.experiments[exp_id]["metrics"][metric_name] = []
        
        self.experiments[exp_id]["metrics"][metric_name].append({
            "value": value,
            "step": step,
            "timestamp": datetime.now().isoformat()
        })
        
        # Log to MLflow if enabled
        if self.use_mlflow:
            try:
                self.mlflow.log_metric(metric_name, value, step=step)
            except Exception as e:
                logger.error(f"Error logging to MLflow: {e}")
    
    def end_experiment(self, exp_id: str, status: str = "completed"):
        """End an experiment."""
        if exp_id not in self.experiments:
            return
        
        self.experiments[exp_id]["status"] = status
        self.experiments[exp_id]["end_time"] = datetime.now().isoformat()
        logger.info(f"Ended experiment {exp_id} with status: {status}")
    
    def get_experiment(self, exp_id: str) -> Dict[str, Any]:
        """Get experiment details."""
        return self.experiments.get(exp_id, {})


class ModelRegistry:
    """Registry for tracking model versions and metadata."""
    
    def __init__(self):
        self.models = {}
    
    def register_model(self, name: str, version: str, metadata: Dict[str, Any], model_path: str):
        """Register a model version."""
        model_id = f"{name}_v{version}"
        self.models[model_id] = {
            "name": name,
            "version": version,
            "model_id": model_id,
            "metadata": metadata,
            "model_path": model_path,
            "registered_at": datetime.now().isoformat(),
            "status": "active"
        }
        logger.info(f"Registered model: {model_id}")
    
    def get_model_info(self, model_id: str) -> Dict[str, Any]:
        """Get model information."""
        return self.models.get(model_id, {})
    
    def list_models(self) -> Dict[str, Any]:
        """List all registered models."""
        return self.models


class PerformanceMonitor:
    """Monitor RAG system performance (latency, accuracy, cost)."""
    
    def __init__(self):
        self.metrics = {
            "latency": [],
            "retrieval_accuracy": [],
            "generation_quality": [],
            "token_count": [],
            "cost": []
        }
    
    def record_query(self, query_id: str, metrics: Dict[str, Any]):
        """Record query metrics."""
        for metric_name, value in metrics.items():
            if metric_name in self.metrics:
                self.metrics[metric_name].append({
                    "query_id": query_id,
                    "value": value,
                    "timestamp": datetime.now().isoformat()
                })
    
    def get_stats(self) -> Dict[str, Any]:
        """Get performance statistics."""
        stats = {}
        for metric_name, values in self.metrics.items():
            if values:
                nums = [v["value"] for v in values if isinstance(v.get("value"), (int, float))]
                if nums:
                    stats[metric_name] = {
                        "mean": sum(nums) / len(nums),
                        "min": min(nums),
                        "max": max(nums),
                        "count": len(nums)
                    }
        return stats
    
    def detect_drift(self, threshold: float = 0.2) -> Dict[str, bool]:
        """Detect performance drift."""
        drift_detected = {}
        # Simplified drift detection: compare recent vs baseline
        for metric_name, values in self.metrics.items():
            if len(values) > 10:
                recent = values[-5:]
                baseline = values[:5]
                recent_avg = sum(v.get("value", 0) for v in recent) / len(recent)
                baseline_avg = sum(v.get("value", 0) for v in baseline) / len(baseline)
                
                if baseline_avg > 0:
                    drift_pct = abs(recent_avg - baseline_avg) / baseline_avg
                    drift_detected[metric_name] = drift_pct > threshold
        
        return drift_detected


class AugmentationLogger:
    """Log RAG augmentation quality (retrieval, generation, context)."""
    
    def __init__(self):
        self.logs = []
    
    def log_rag_interaction(self, query: str, retrieval_results: int, 
                           context_quality: float, generation_score: float = None):
        """Log a RAG interaction."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "retrieval_results": retrieval_results,
            "context_quality": context_quality,
            "generation_score": generation_score
        }
        self.logs.append(entry)
    
    def get_augmentation_stats(self) -> Dict[str, Any]:
        """Get RAG augmentation statistics."""
        if not self.logs:
            return {}
        
        retrieval_counts = [log["retrieval_results"] for log in self.logs]
        context_qualities = [log["context_quality"] for log in self.logs]
        
        return {
            "avg_retrieval_results": sum(retrieval_counts) / len(retrieval_counts),
            "avg_context_quality": sum(context_qualities) / len(context_qualities),
            "total_interactions": len(self.logs)
        }
