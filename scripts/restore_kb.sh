#!/usr/bin/env bash
# Verify SHA-256 checksum and restore an AI-service KB dump into PostgreSQL/ParadeDB.
# Designed for EC2 production restore without rebuilding embeddings/indexes on EC2.
#
# Usage:
#   DATABASE_URL=postgresql://ai_app:pw@localhost:5432/ai ./scripts/restore_kb.sh [--skip-verify] backups/ai_kb_....dump

set -euo pipefail

DATABASE_URL="${DATABASE_URL:?DATABASE_URL must be set}"
SKIP_VERIFY=false
DUMP_FILE=""

for arg in "$@"; do
  case "${arg}" in
    --skip-verify)
      SKIP_VERIFY=true
      ;;
    -*)
      echo "[restore_kb] ERROR: Unknown option: ${arg}" >&2
      echo "Usage: restore_kb.sh [--skip-verify] <dump_file>" >&2
      exit 1
      ;;
    *)
      if [[ -z "${DUMP_FILE}" ]]; then
        DUMP_FILE="${arg}"
      else
        echo "[restore_kb] ERROR: Unexpected argument: ${arg}" >&2
        exit 1
      fi
      ;;
  esac
done

if [[ -z "${DUMP_FILE}" ]]; then
  echo "Usage: restore_kb.sh [--skip-verify] <dump_file>" >&2
  exit 1
fi

SHA_FILE="${DUMP_FILE}.sha256"

if [[ ! -f "${DUMP_FILE}" ]]; then
  echo "[restore_kb] ERROR: Dump file not found: ${DUMP_FILE}" >&2
  exit 1
fi

if [[ "${SKIP_VERIFY}" == "true" ]]; then
  echo "[restore_kb] WARNING: --skip-verify set; skipping SHA-256 verification." >&2
else
  if [[ ! -f "${SHA_FILE}" ]]; then
    echo "[restore_kb] ERROR: Checksum file ${SHA_FILE} not found (pass --skip-verify to override)." >&2
    exit 1
  fi
  echo "[restore_kb] Verifying checksum from ${SHA_FILE} ..."
  DUMP_DIR="$(dirname "${DUMP_FILE}")"
  SHA_BASENAME="$(basename "${SHA_FILE}")"
  if command -v sha256sum >/dev/null 2>&1; then
    (cd "${DUMP_DIR}" && sha256sum -c "${SHA_BASENAME}")
  else
    (cd "${DUMP_DIR}" && shasum -a 256 -c "${SHA_BASENAME}")
  fi
fi

echo "[restore_kb] Restoring ${DUMP_FILE} into target database ..."
pg_restore \
  --clean \
  --if-exists \
  --exit-on-error \
  --single-transaction \
  --no-owner \
  --no-privileges \
  --dbname="${DATABASE_URL}" \
  "${DUMP_FILE}"

echo "[restore_kb] Restore complete."
