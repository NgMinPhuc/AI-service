#!/usr/bin/env bash
# Download Qwen3-Embedding-0.6B or BAAI/bge-reranker-v2-m3 from Hugging Face into a local
# model directory (mounted read-only as /models in the AI-service Docker container).
#
# Usage:
#   ./scripts/download_model.sh [TARGET_DIR]
#   ./scripts/download_model.sh --reranker [TARGET_DIR]
#   MODEL_REVISION=<commit_sha> ./scripts/download_model.sh /var/lib/ai-models/Qwen3-Embedding-0.6B
#   MODEL_REVISION=<commit_sha> ./scripts/download_model.sh --reranker /var/lib/ai-models/bge-reranker-v2-m3

set -euo pipefail

MODE="embed"
if [[ "${1:-}" == "--reranker" || "${1:-}" == "reranker" ]]; then
    MODE="reranker"
    shift
elif [[ "${1:-}" == "--embed" || "${1:-}" == "embed" ]]; then
    MODE="embed"
    shift
fi

if [[ "${MODE}" == "reranker" ]]; then
    MODEL_REPO="${MODEL_REPO:-BAAI/bge-reranker-v2-m3}"
    MODEL_REVISION="${MODEL_REVISION:-main}"
    TARGET_DIR="${1:-${RERANK_MODEL_PATH:-./models/bge-reranker-v2-m3}}"
else
    MODEL_REPO="${MODEL_REPO:-Qwen/Qwen3-Embedding-0.6B}"
    # Pinned Hugging Face commit SHA for reproducible embeddings across dev/EC2.
    MODEL_REVISION="${MODEL_REVISION:-c54f2e6e80b2d7b7de06f51cec4959f6b3e03418}"
    TARGET_DIR="${1:-${EMBED_MODEL_PATH:-./models/Qwen3-Embedding-0.6B}}"
fi

mkdir -p "${TARGET_DIR}"

echo "[download_model] Downloading ${MODEL_REPO}@${MODEL_REVISION} -> ${TARGET_DIR}"

python3 - "${MODEL_REPO}" "${MODEL_REVISION}" "${TARGET_DIR}" <<'PY'
import sys
from pathlib import Path

repo_id, revision, target_dir = sys.argv[1], sys.argv[2], sys.argv[3]

try:
    from huggingface_hub import snapshot_download
except ImportError as exc:
    raise SystemExit(
        "huggingface_hub is required. Install with: pip install huggingface-hub"
    ) from exc

path = snapshot_download(
    repo_id=repo_id,
    revision=revision,
    local_dir=target_dir,
    local_dir_use_symlinks=False,
)
print(f"[download_model] Saved model snapshot to {Path(path).resolve()}")
PY

echo "${MODEL_REPO}@${MODEL_REVISION}" > "${TARGET_DIR}/.model_revision"
echo "[download_model] Done."
