#!/usr/bin/env bash
# Export the AI-service PostgreSQL/ParadeDB database (KB chunks, BM25/pgvector indexes,
# and verified card bank) into a custom-format dump with a SHA-256 checksum.
#
# Usage:
#   DATABASE_URL=postgresql://ai_app:pw@localhost:5432/ai ./scripts/export_kb.sh [OUTPUT_DIR]

set -euo pipefail

DATABASE_URL="${DATABASE_URL:?DATABASE_URL must be set}"
OUTPUT_DIR="${1:-./backups}"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DUMP_FILE="${OUTPUT_DIR}/ai_kb_${TIMESTAMP}.dump"
SHA_FILE="${DUMP_FILE}.sha256"

mkdir -p "${OUTPUT_DIR}"

echo "[export_kb] Dumping database to ${DUMP_FILE} ..."
pg_dump \
  --format=custom \
  --no-owner \
  --no-privileges \
  --file="${DUMP_FILE}" \
  "${DATABASE_URL}"

BASENAME="$(basename "${DUMP_FILE}")"
if command -v sha256sum >/dev/null 2>&1; then
  (cd "${OUTPUT_DIR}" && sha256sum "${BASENAME}") > "${SHA_FILE}"
else
  (cd "${OUTPUT_DIR}" && shasum -a 256 "${BASENAME}") > "${SHA_FILE}"
fi

echo "[export_kb] Wrote ${DUMP_FILE}"
echo "[export_kb] Checksum: $(cat "${SHA_FILE}")"
