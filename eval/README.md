# Evaluation Harness (`eval/`)

Config-driven ablation harness for AI-service experiments **A1–A16**.

## Honest Runner Policy

Suites that require live model/retriever execution (`retrieval`, `workflow`, `scoring`, `guard`)
**raise `NotImplementedError`** when invoked without a real `adapter` callable. Offline unit tests
must explicitly opt in via `allow_fixture_fallback=True`.

Only the `policy` suite (`A11`, `A12`, `A15`) includes a built-in latent-$\theta$ Monte Carlo
persona simulator that runs without an external adapter.

## A1–A16 Status Matrix

| ID | Suite | YAML Config in `eval/configs/` | Real Adapter Status |
|---|---|---|---|
| A1 | `retrieval` (BM25 / vector / hybrid) | `a1_retrieval_hybrid.yaml` | Pending real adapter |
| A2 | `retrieval` (embedding model ablation) | Pending | Pending real adapter |
| A3 | `retrieval` (heading_path filter) | Pending | Pending real adapter |
| A4 | `retrieval` (reranker ablation) | Pending | Pending real adapter |
| A5 | `workflow` (card-build default) | `a5_workflow_default.yaml` | Pending real adapter |
| A6 | `workflow` (revise loop ablation) | Pending | Pending real adapter |
| A7 | `workflow` (dedup ablation) | Pending | Pending real adapter |
| A8 | `workflow` (L2 generator model) | Pending | Pending real adapter |
| A9 | `workflow` (L3 verifier model) | Pending | Pending real adapter |
| A10 | `scoring` (RAG-grounded L1) | `a10_scoring_rag.yaml` | Pending real adapter |
| A11 | `policy` (random / no-profile baseline) | Pending | Built-in persona simulator |
| A12 | `policy` (gap-Beta adaptive) | `a12_policy_gap_beta.yaml` | Built-in persona simulator |
| A13 | `scoring` / E2E | Pending | Pending real adapter |
| A14 | `scoring` (L1 model ablation) | Pending | Pending real adapter |
| A15 | `policy` (confidence weighting) | Pending | Built-in persona simulator |
| A16 | `guard` (code + Jev G1) | `a16_guard_code_jev.yaml` | Pending real adapter |

## Usage

```bash
# Dry-run a config (no adapter execution)
python -m ai_service.cli eval --config eval/configs/a1_retrieval_hybrid.yaml --dry-run

# Aggregate completed runs into Markdown or CSV
python -m ai_service.cli eval --aggregate --runs-dir eval/runs --format markdown
```
