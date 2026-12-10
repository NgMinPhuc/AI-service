# Plan 013: Separate prior-session asked cards from current-session asked cards

- **Status**: Completed
- **Date**: 2026-12-11
- **Target Components**: `src/ai_service/domain/policy/{models.py,engine.py,picker.py}`, `src/ai_service/application/session/{init.py,policy.py,proto_mapper.py}`, `src/ai_service/infrastructure/postgres/card_bank.py`, `proto/shared/ai/session_state.proto`, `src/gen/`, `tests/`

## 1. Objective & Scope
- Fix bug where users get "No opening question available" when all cards for a skill were asked in previous sessions, because `init_session_state` merges `previously_asked_card_ids` into `SessionState.asked_card_ids` (hard-excluded).
- Keep prior-session card IDs separate in `SessionState.prior_asked_card_ids` while `asked_card_ids` tracks only current-session cards.
- Plumb `prior_exclude_ids` through `CardPicker.pick`, `PostgresCardBank.pick`, `InMemoryCardBank.pick`, `init_session`, and `_select_next_card`.
- Persist `prior_asked_card_ids` in `SessionState` protobuf (field 15) and `proto_mapper.py` with backward compatibility for old states without the field.

## 2. Implementation Steps
- [x] **Step 1: Domain models, engine & picker protocol** — Add `prior_asked_card_ids: tuple[str, ...] = ()` to `SessionState`; update `init_session_state` to populate `prior_asked_card_ids` instead of `asked_card_ids`; add `prior_exclude_ids: Collection[str] = ()` to `CardPicker.pick`.
- [x] **Step 2: CardBank implementations** — Add `prior_exclude_ids: Collection[str] = ()` to `PostgresCardBank.pick` and `InMemoryCardBank.pick` and forward it to `select_card_from_pool`.
- [x] **Step 3: Application session init & policy** — Pass `prior_exclude_ids=state.prior_asked_card_ids` in `init_session` and every `card_picker.pick` call in `_select_next_card`.
- [x] **Step 4: Proto & proto_mapper** — Add `repeated string prior_asked_card_ids = 15;` to `proto/shared/ai/session_state.proto`, regenerate `src/gen` with `buf generate proto/shared`, and map `prior_asked_card_ids` in `session_state_from_proto` / `session_state_to_proto`.
- [x] **Step 5: Tests & verification** — Update existing tests and add tests covering: prior-session cards all used -> reuse; unasked card preferred over prior-asked; current-session asked cards still hard-excluded; proto round-trip and loading old state without field 15. Run pytest, ruff, mypy.

## 3. Verification Checklist
- [x] `pytest -q tests/domain/policy tests/application/session` — 49 passed
- [x] `ruff check` on touched files — All checks passed
- [x] `mypy` on touched `src/ai_service/` packages — 0 errors in `src/ai_service/`
- [x] Clean commit on feature branch `NgMinPhuc/fix-prior-asked-cards` (no push, no PR)

## 4. Completion Summary
- **Completed**: 2026-12-11 | **Deliverables**: Separated `SessionState.prior_asked_card_ids` from `asked_card_ids`, plumbed `prior_exclude_ids` through `CardPicker` / `PostgresCardBank` / `InMemoryCardBank` / `init_session` / `_select_next_card`, added field 15 `prior_asked_card_ids` to `proto/shared/ai/session_state.proto` + regenerated `src/gen/`, and added unit tests.
- **Notes**: `Interview-proto` repo needs the same `repeated string prior_asked_card_ids = 15;` field added to `proto/ai/session_state.proto` so future `sync-proto.sh` runs preserve it.
