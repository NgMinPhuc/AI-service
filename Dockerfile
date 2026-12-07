FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app/src/gen:/app \
    GRPC_PORT=8103 \
    SKILLS_TAXONOMY_PATH=/app/taxonomy/skills.yaml \
    MIGRATIONS_DIR=/app/migrations \
    EMBED_MODEL_PATH=/models/Qwen3-Embedding-0.6B

WORKDIR /app

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /sbin/nologin --create-home appuser \
    && mkdir -p /models \
    && chown -R appuser:appgroup /models

COPY pyproject.toml README.md ./
COPY src ./src
COPY eval ./eval
COPY migrations ./migrations
COPY taxonomy ./taxonomy

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu . \
    && chown -R appuser:appgroup /app

USER appuser

VOLUME ["/models"]
EXPOSE 8103

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import grpc, os, sys; from grpc_health.v1 import health_pb2, health_pb2_grpc; ch = grpc.insecure_channel(f'127.0.0.1:{os.environ.get(\"GRPC_PORT\", \"8103\")}'); resp = health_pb2_grpc.HealthStub(ch).Check(health_pb2.HealthCheckRequest(service=''), timeout=3); sys.exit(0 if resp.status == health_pb2.HealthCheckResponse.SERVING else 1)"]

ENTRYPOINT ["python", "-m", "ai_service.main"]
