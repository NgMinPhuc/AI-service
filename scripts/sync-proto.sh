#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${ROOT_DIR}/proto/shared"
TAXONOMY_TARGET="${ROOT_DIR}/taxonomy/skills.yaml"
PROTO_DIR="${INTERVIEW_PROTO_DIR:-${ROOT_DIR}/../Interview-proto}"
REPO_SLUG="NgMinPhuc/Interview-proto"

FILES=(
  "common/common.proto"
  "ai/session_state.proto"
  "ai/session_service.proto"
  "ai/knowledge_service.proto"
  "ai/admin_service.proto"
  "identity/identity.proto"
)

SHA="${1:-}"
if [ -z "${SHA}" ] && [ -f "${TARGET_DIR}/SOURCE" ]; then
  SHA="$(tr -d '[:space:]' < "${TARGET_DIR}/SOURCE")"
fi

if [ -z "${SHA}" ]; then
  echo "Usage: $0 <interview-proto-sha>" >&2
  exit 1
fi

if ! [[ "${SHA}" =~ ^[0-9a-f]{40}$ ]]; then
  echo "Error: expected a 40-character git SHA, got '${SHA}'" >&2
  exit 1
fi

rm -rf "${TARGET_DIR}"
mkdir -p "${TARGET_DIR}" "$(dirname "${TAXONOMY_TARGET}")"

if [ -d "${PROTO_DIR}/.git" ] && git -C "${PROTO_DIR}" cat-file -e "${SHA}^{commit}" 2>/dev/null; then
  echo "Syncing protos and taxonomy from local ${PROTO_DIR} @ ${SHA}"
  for f in "${FILES[@]}"; do
    mkdir -p "${TARGET_DIR}/$(dirname "${f}")"
    git -C "${PROTO_DIR}" show "${SHA}:proto/${f}" > "${TARGET_DIR}/${f}"
  done
  git -C "${PROTO_DIR}" show "${SHA}:taxonomy/skills.yaml" > "${TAXONOMY_TARGET}"
else
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "${TMP_DIR}"' EXIT
  echo "Syncing protos and taxonomy from GitHub ${REPO_SLUG} @ ${SHA}"
  if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
    for f in "${FILES[@]}"; do
      mkdir -p "${TARGET_DIR}/$(dirname "${f}")"
      gh api "repos/${REPO_SLUG}/contents/proto/${f}?ref=${SHA}" --jq '.content' | base64 -d > "${TARGET_DIR}/${f}"
    done
    gh api "repos/${REPO_SLUG}/contents/taxonomy/skills.yaml?ref=${SHA}" --jq '.content' | base64 -d > "${TAXONOMY_TARGET}"
  else
    git clone --quiet "https://github.com/${REPO_SLUG}.git" "${TMP_DIR}/proto"
    for f in "${FILES[@]}"; do
      mkdir -p "${TARGET_DIR}/$(dirname "${f}")"
      git -C "${TMP_DIR}/proto" show "${SHA}:proto/${f}" > "${TARGET_DIR}/${f}"
    done
    git -C "${TMP_DIR}/proto" show "${SHA}:taxonomy/skills.yaml" > "${TAXONOMY_TARGET}"
  fi
fi

printf '%s\n' "${SHA}" > "${TARGET_DIR}/SOURCE"
echo "Synced ${#FILES[@]} proto files and taxonomy/skills.yaml (SOURCE=${SHA})"
