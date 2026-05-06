# Deployment Guide

## Overview
This guide covers deploying the Healthcare RAG system to production environments (local, cloud, Kubernetes).

## Local Development

### Prerequisites
- Python 3.11+
- Docker (optional)
- 8GB RAM minimum, 16GB recommended
- GPU recommended for inference (optional)

### Installation

```bash
# Clone repository
git clone <repo-url>
cd healthcare_analytics

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Create .env file
cp .env.example .env
# Edit .env with your API keys and configuration
```

### Running Locally

```bash
# 1. Start the API server
python -m uvicorn api.server:app --reload --host 0.0.0.0 --port 8000

# 2. Access API documentation
# Open http://localhost:8000/docs in browser

# 3. Run quick start demo
python quickstart.py

# 4. Launch Jupyter notebook
jupyter notebook notebooks/demo.ipynb
```

## Docker Deployment

### Building Docker Image

```bash
# Build image
docker build -t healthcare-rag:latest .

# Tag for registry
docker tag healthcare-rag:latest myregistry/healthcare-rag:1.0.0
```

### Single Container (Production)

```bash
# Run with environment variables
docker run -d \
  --name healthcare-rag-api \
  -p 8000:8000 \
  -e OPENAI_API_KEY=$OPENAI_API_KEY \
  -e LLM_MODEL=gpt-4 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/logs:/app/logs \
  --health-cmd='curl -f http://localhost:8000/health' \
  --health-interval=30s \
  healthcare-rag:latest

# View logs
docker logs -f healthcare-rag-api

# Stop container
docker stop healthcare-rag-api
```

### Docker Compose (Full Stack)

```bash
# Start with Chroma vector DB
docker-compose up -d

# Scale to multiple workers
docker-compose up -d --scale rag-api=3

# View all services
docker-compose ps

# Stop all services
docker-compose down
```

### Docker Compose with GPU Support

Add to `docker-compose.yml`:
```yaml
services:
  rag-api:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

## Kubernetes Deployment

### Prerequisites
- Kubernetes cluster (1.24+)
- kubectl CLI
- Docker registry access

### Deployment Files

Create `k8s/deployment.yaml`:
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: healthcare-rag
  labels:
    app: healthcare-rag
spec:
  replicas: 3
  selector:
    matchLabels:
      app: healthcare-rag
  template:
    metadata:
      labels:
        app: healthcare-rag
    spec:
      containers:
      - name: api
        image: myregistry/healthcare-rag:1.0.0
        ports:
        - containerPort: 8000
        env:
        - name: OPENAI_API_KEY
          valueFrom:
            secretKeyRef:
              name: api-secrets
              key: openai-api-key
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
          limits:
            memory: "4Gi"
            cpu: "2000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 5
```

Create `k8s/service.yaml`:
```yaml
apiVersion: v1
kind: Service
metadata:
  name: healthcare-rag-service
spec:
  type: LoadBalancer
  selector:
    app: healthcare-rag
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8000
```

### Deploy to Kubernetes

```bash
# Create secrets
kubectl create secret generic api-secrets --from-literal=openai-api-key=$OPENAI_API_KEY

# Apply deployments
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml

# Check status
kubectl get deployments
kubectl get pods
kubectl get svc

# View logs
kubectl logs -f deployment/healthcare-rag

# Scale replicas
kubectl scale deployment healthcare-rag --replicas=5
```

## AWS Deployment

### ECR (Elastic Container Registry)

```bash
# Get login token
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com

# Tag image
docker tag healthcare-rag:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/healthcare-rag:latest

# Push to ECR
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/healthcare-rag:latest
```

### ECS (Elastic Container Service)

1. Create ECS cluster
2. Register task definition with ECR image
3. Create service with load balancer
4. Configure auto-scaling based on metrics

### Lambda (Serverless)

For serverless deployment, wrap FastAPI in AWS Lambda handler (requires serverless-wsgi).

## GCP Deployment

### Cloud Run

```bash
# Authenticate
gcloud auth configure-docker

# Tag image
docker tag healthcare-rag:latest gcr.io/<project-id>/healthcare-rag:latest

# Push to GCR
docker push gcr.io/<project-id>/healthcare-rag:latest

# Deploy to Cloud Run
gcloud run deploy healthcare-rag \
  --image gcr.io/<project-id>/healthcare-rag:latest \
  --platform managed \
  --region us-central1 \
  --memory 4Gi \
  --set-env-vars OPENAI_API_KEY=sk-...
```

### Cloud Run with Traffic Splitting (Canary)

```bash
# Deploy new version
gcloud run deploy healthcare-rag \
  --image gcr.io/<project-id>/healthcare-rag:new-version:latest \
  --region us-central1 \
  --traffic old-version=90,new-version=10
```

## Azure Deployment

### Container Instances (ACI)

```bash
# Create registry
az acr create --resource-group mygroup --name myregistry --sku Basic

# Push image
az acr build --registry myregistry --image healthcare-rag:latest .

# Deploy
az container create \
  --resource-group mygroup \
  --name healthcare-rag \
  --image myregistry.azurecr.io/healthcare-rag:latest \
  --cpu 2 --memory 4 \
  --port 8000 \
  --environment-variables OPENAI_API_KEY=$OPENAI_API_KEY
```

### Azure Kubernetes Service (AKS)

```bash
# Create cluster
az aks create --resource-group mygroup --name myakscluster --node-count 3

# Get credentials
az aks get-credentials --resource-group mygroup --name myakscluster

# Deploy
kubectl apply -f k8s/deployment.yaml
```

## Monitoring & Observability

### Prometheus Metrics

```yaml
# Scrape configuration
scrape_configs:
  - job_name: 'healthcare-rag'
    static_configs:
      - targets: ['localhost:8001']
```

### Logging

```bash
# View application logs
docker logs healthcare-rag-api

# Stream logs to Cloud Logging (GCP)
gcloud logging write healthcare-rag-log "message" --severity=INFO

# Forward to ELK Stack
# Configure Filebeat to ship logs to Elasticsearch
```

### Tracing

```python
# Add distributed tracing with Jaeger
from jaeger_client import Config

config = Config(
    config={
        'sampler': {'type': 'const', 'param': 1},
        'logging': True,
    },
    service_name='healthcare-rag',
)
jaeger_tracer = config.initialize_tracer()
```

## Performance Optimization

### Caching
```python
# Enable Redis caching
from redis import Redis
cache = Redis(host='localhost', port=6379, db=0)
```

### Load Balancing
- Use sticky sessions for stateful operations
- Configure health checks (TCP/HTTP)
- Set up circuit breaker pattern

### Auto-scaling
- Set CPU/memory thresholds
- Configure target group health checks
- Define scale-down cooldown period

## Cost Optimization

1. **API Costs**: Use cheaper embedding models (local) for retrieval
2. **Compute**: Use auto-scaling to minimize idle resources
3. **Storage**: Archive old logs to cold storage
4. **Bandwidth**: Enable compression for API responses

## Security Checklist

- [ ] All API keys stored in secrets management (AWS Secrets, GCP Secret Manager, Azure Key Vault)
- [ ] TLS/SSL enabled (HTTPS)
- [ ] API rate limiting configured
- [ ] CORS properly configured
- [ ] Network policies restricting access
- [ ] Regular security audits and penetration testing
- [ ] Encrypted data at rest (using provider encryption)
- [ ] Encrypted data in transit (TLS 1.3)
- [ ] HIPAA compliance verified (for healthcare data)

## Rollback Procedures

### Docker
```bash
# Rollback to previous image
docker pull myregistry/healthcare-rag:previous-version
docker run -d --name healthcare-rag-rollback <image-id>
```

### Kubernetes
```bash
# Rollback deployment
kubectl rollout history deployment/healthcare-rag
kubectl rollout undo deployment/healthcare-rag --to-revision=1
```

### Cloud Run (GCP)
```bash
# Traffic routing
gcloud run services update-traffic healthcare-rag --to-revisions LATEST=0,<previous-revision>=100
```

## Support & Troubleshooting

- Check application logs for errors
- Verify API keys and configuration
- Monitor system resources (CPU, memory, disk)
- Check vector DB connectivity
- Test with `/health` endpoint
- Review deployment-specific documentation for cloud providers
