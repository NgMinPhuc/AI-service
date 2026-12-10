---
paths:
  - "**/*.sql"
  - "**/{migrations,migration,migrate,db,database,schema,schemas,sql,models,entities,repositories,repository,persistence}/**"
  - "**/*{repository,repo,dao,store,query,queries,model,entity,schema}*"
  - "**/*{Repository,Repo,Dao,DAO,Store,Query,Model,Entity,Schema}*"
---
# Database Rules (relational or NoSQL, any engine)

## Queries
- **Parameterized queries only.** Never build queries by string concatenation or interpolation, including ORDER BY and LIMIT (allow-list those).
- Select only the needed columns or fields. No `SELECT *` in application code.
- No N+1: batch or join instead of querying inside loops. Check the number of queries per request.
- Every unbounded list query has a `LIMIT` or pagination. Every query on a large table uses an index. Check the query plan (`EXPLAIN` or equivalent) for new queries on hot paths.

## Schema design
- Every table or collection has a primary key and `created_at` / `updated_at` stored in UTC.
- Enforce integrity in the database: NOT NULL, foreign keys, UNIQUE and CHECK constraints (or schema validation for NoSQL). Don't rely on application code alone.
- Correct types: decimal or integer minor units for money (never float), proper timestamp types with timezone, booleans not 0/1 strings, enums or lookup tables for fixed sets.
- Naming: consistent `snake_case` (or the project's style), plural or singular consistently, `<table>_id` for foreign keys.
- Index for real query patterns (WHERE / JOIN / ORDER BY columns, composite in selectivity order). Every index costs writes, so remove unused ones.

## Migrations
- Every schema change is a versioned migration in the repo. Never change a production schema by hand.
- **Never edit a migration that has run anywhere shared.** Add a new one.
- Each migration has a tested **down/rollback**, or is explicitly marked irreversible with a reason.
- Zero-downtime pattern: **expand → migrate → contract**:
  1. Add the new nullable column or table, and deploy code that writes both.
  2. Backfill in **batches** (e.g. 1k-10k rows), throttled and resumable.
  3. Switch reads, then remove the old column in a later release.
- Avoid long locks on big tables: create indexes concurrently/online where supported, never add a NOT NULL column with a volatile default in one step, and split large updates.
- Data migrations are separate from schema migrations, and idempotent (safe to re-run).

## Transactions & concurrency
- Keep transactions short. No network calls, user waits or heavy computation inside them.
- Choose the isolation level deliberately. Prevent lost updates with optimistic locking (a version column) or `SELECT … FOR UPDATE`.
- Acquire locks in a consistent order to avoid deadlocks. Retry deadlock or serialization errors with backoff.

## Connections
- Use a connection pool with a bounded size, timeouts and statement timeouts. Close every cursor and result set.

## Data safety
- No production data in dev or test. Use synthetic or anonymized data.
- Soft-delete or archive only when there is a business need. Respect retention and "right to erasure" requirements for PII.
- Encrypt sensitive columns where required. Never log full rows containing PII.
