# ExperimentManager — Public API Design

**Phase 1C pre-implementation design document**

*This document is written against the existing codebase: `src/core/models.py`, `src/core/enums.py`, and `src/database/experiment_store.py`. All field names, types, and enum values reference those files directly. No implementation code appears here.*

---

## 1. Purpose

`ExperimentManager` is the orchestration layer for the experiment lifecycle. Its job is to enforce the research pipeline sequence and keep the `Experiment` record consistent as artifacts are attached to it.

Concretely, it answers:
- In what order must pipeline artifacts be attached?
- Is this experiment in the right state to accept this artifact?
- Do the IDs on the incoming artifact actually match what's recorded in the experiment?
- When should `status`, `passed`, `completed_at`, and `failure_*` fields be set?
- Who saves the updated experiment after each transition?

None of those questions belong in `ExperimentStore`. None of them belong in the modules that produce the artifacts (backtesting, scoring, etc.). They belong in a single place that owns the lifecycle.

---

## 2. Why Not Just Expand ExperimentStore?

`ExperimentStore` is a storage primitive. It reads and writes experiment JSON. It has no opinion about:

- What order artifacts must arrive in
- Whether `strategy_id` in the experiment matches `spec_id` in the `GeneratedStrategy`
- Whether an experiment in `FAILED` status can accept a backtest result (it cannot)
- When `completed_at` should be set

Mixing lifecycle logic into `ExperimentStore` would violate the single-responsibility boundary that makes both classes testable in isolation. `ExperimentStore` tests use `tmp_path` and verify file layout. `ExperimentManager` tests need to verify state transitions and validation errors without caring about file layout at all.

The relationship is: `ExperimentManager` depends on `ExperimentStore`. `ExperimentStore` knows nothing about `ExperimentManager`.

---

## 3. Experiment Lifecycle

States are the four values of `ExperimentStatus` from `src/core/enums.py`.

```
                    ┌─────────────────┐
                    │   (created)     │
                    │                 │
                    ▼                 │
              ┌──────────┐           │
              │ RUNNING  │───────────┘  ← create_experiment()
              └──────────┘
                 │      │
     finalize()  │      │  fail()
                 ▼      ▼
          ┌──────────┐  ┌────────┐
          │COMPLETED │  │ FAILED │
          └──────────┘  └────────┘
                 │
          (future)│  archive()
                  ▼
           ┌──────────┐
           │ ARCHIVED │  ← Phase 2+, not in Phase 1C
           └──────────┘
```

**Rules:**
- Every experiment is created in `RUNNING` state.
- All `attach_*` methods require `RUNNING` state. Attaching to a `COMPLETED` or `FAILED` experiment raises an error.
- `finalize_experiment` transitions `RUNNING` → `COMPLETED`.
- `fail_experiment` transitions `RUNNING` → `FAILED`. Any `RUNNING` experiment can be failed at any stage — you do not need all artifacts attached.
- `COMPLETED` and `FAILED` are terminal states for Phase 1C. The `ARCHIVED` transition is not implemented yet.
- There is no reopen or undo. An experiment that is completed or failed stays that way. If you need to retry, create a new experiment with the failed one as `parent_experiment_id`.

---

## 4. Public Methods

### 4.1 `create_experiment`

```
create_experiment(
    name: str,
    hypothesis_id: str,
    spec_id: str,
    *,
    parent_experiment_id: Optional[str] = None,
    tags: Optional[list[str]] = None,
    notes: Optional[str] = None,
) -> Experiment
```

**What it does:**
Creates a new `Experiment` with `status=RUNNING`, auto-generates an `id` and `created_at`, and persists it via the store.

**Accepts:**
- `name` — human-readable slug (e.g., `"sma-crossover-v1"`). Must be non-empty after strip.
- `hypothesis_id` — ID of the `Hypothesis` this experiment tests. Must be non-empty after strip.
- `spec_id` — ID of the `StrategySpec` that defines this experiment. Must be non-empty after strip.
- `parent_experiment_id` — optional ID of the experiment this one was derived from (lineage).
- `tags` — optional list of string labels. Stored in `Experiment.tags`.
- `notes` — optional free-text annotation. Stored in `Experiment.human_notes`.

**Validation:**
- `name` is non-empty.
- `hypothesis_id` is non-empty.
- `spec_id` is non-empty.
- No duplicate name check in Phase 1C (experiment IDs are UUIDs; duplicate names are allowed).

**Returns:** The newly created `Experiment` object with `status=RUNNING`.

**Saves:** Yes, via `store.save_experiment(experiment)` before returning.

**Does not:**
- Verify that `hypothesis_id` refers to a real `Hypothesis` on disk (no Hypothesis store exists yet).
- Verify that `spec_id` refers to a real `StrategySpec` on disk (no Spec store exists yet).
- Verify that `spec.hypothesis_id == hypothesis_id` (cross-validation deferred to Phase 2).

---

### 4.2 `attach_research_note`

```
attach_research_note(
    experiment_id: str,
    note: ResearchNote,
) -> Experiment
```

**What it does:**
Records that a `ResearchNote` contributed context to this experiment. Appends `note.id` to `experiment.source_note_ids`.

**Note:** `Experiment` does not currently have a `source_note_ids` field. Phase 1C adds `source_note_ids: list[str] = field(default_factory=list)` to the `Experiment` dataclass as part of this implementation.

**Accepts:**
- `experiment_id` — must be non-empty.
- `note` — a `ResearchNote` instance.

**Validation:**
- `experiment_id` is non-empty.
- Experiment exists in the store.
- Experiment status is `RUNNING`.
- `note.id` is not already in `experiment.source_note_ids` (no duplicate entries).

**Returns:** The updated `Experiment` with `note.id` appended to `source_note_ids`.

**Saves:** Yes.

**Phase 1C status:** Implement. Requires model field addition.

---

### 4.3 `attach_hypothesis`

```
attach_hypothesis(
    experiment_id: str,
    hypothesis: Hypothesis,
) -> Experiment
```

**What it does:**
Validates that the `Hypothesis` object you're working with is the one recorded in the experiment. This is a guard against cross-wiring objects from different experiments mid-pipeline.

`Experiment.hypothesis_id` is set at creation and does not change. This method does not mutate the experiment.

**Accepts:**
- `experiment_id` — must be non-empty.
- `hypothesis` — a `Hypothesis` instance.

**Validation:**
- `experiment_id` is non-empty.
- Experiment exists in the store.
- Experiment status is `RUNNING`.
- `hypothesis.id == experiment.hypothesis_id`. If not, raises `ValueError` with a message naming both IDs.

**Returns:** The `Experiment` unchanged (confirms the relationship without mutation).

**Saves:** No. No state changes.

**Phase 1C status:** Implement (no model change required, simple guard).

---

### 4.4 `attach_strategy_spec`

```
attach_strategy_spec(
    experiment_id: str,
    spec: StrategySpec,
) -> Experiment
```

**What it does:**
Validates that the `StrategySpec` object you're working with is the one recorded in the experiment. Like `attach_hypothesis`, this is a cross-wiring guard.

Also validates that `spec.hypothesis_id` matches `experiment.hypothesis_id`, confirming the full chain: ResearchNote → Hypothesis → StrategySpec → Experiment.

**Accepts:**
- `experiment_id` — must be non-empty.
- `spec` — a `StrategySpec` instance.

**Validation:**
- `experiment_id` is non-empty.
- Experiment exists in the store.
- Experiment status is `RUNNING`.
- `spec.id == experiment.spec_id`. If not, raises `ValueError`.
- `spec.hypothesis_id == experiment.hypothesis_id`. If not, raises `ValueError`.

**Returns:** The `Experiment` unchanged.

**Saves:** No.

**Phase 1C status:** Implement (no model change required, simple guard).

---

### 4.5 `attach_generated_strategy`

```
attach_generated_strategy(
    experiment_id: str,
    strategy: GeneratedStrategy,
) -> Experiment
```

**What it does:**
Records that a `GeneratedStrategy` has been produced for this experiment. Sets `experiment.strategy_id = strategy.id`. This is the first lifecycle mutation after creation.

**Accepts:**
- `experiment_id` — must be non-empty.
- `strategy` — a `GeneratedStrategy` instance.

**Validation:**
- `experiment_id` is non-empty.
- Experiment exists in the store.
- Experiment status is `RUNNING`.
- `experiment.strategy_id` is currently `None`. Re-attaching a strategy raises `ValueError` with message indicating the existing strategy ID. If you need to replace a strategy, use `fail_experiment` and create a new experiment.
- `strategy.spec_id == experiment.spec_id`. Mismatches indicate the strategy was generated from a different spec.
- `strategy.validation_status` is `ValidationStatus.PASSED`. Attaching code that failed validation raises `ValueError`. Attaching code with `PENDING` status raises `ValueError` — code must be validated before being attached.

**Returns:** The updated `Experiment` with `strategy_id` set.

**Saves:** Yes.

---

### 4.6 `attach_backtest_result`

```
attach_backtest_result(
    experiment_id: str,
    result: BacktestResult,
) -> Experiment
```

**What it does:**
Records the backtest output. Sets `experiment.backtest_result_id = result.id`.

**Accepts:**
- `experiment_id` — must be non-empty.
- `result` — a `BacktestResult` instance.

**Validation:**
- `experiment_id` is non-empty.
- Experiment exists in the store.
- Experiment status is `RUNNING`.
- `experiment.strategy_id` is not `None`. A backtest cannot be attached before a strategy (enforces pipeline order).
- `experiment.backtest_result_id` is currently `None`. Re-attaching raises `ValueError`.
- `result.strategy_id == experiment.strategy_id`. Mismatches indicate the result is from a different strategy.
- `result.spec_id == experiment.spec_id`. Belt-and-suspenders cross-check.
- `result.error is None`. If the backtest run crashed, the caller should use `fail_experiment` instead of attaching the failed result. A `BacktestResult` with a non-None `error` field is a record of a crash, not a valid pipeline output.

**Returns:** The updated `Experiment` with `backtest_result_id` set.

**Saves:** Yes.

---

### 4.7 `attach_scorecard`

```
attach_scorecard(
    experiment_id: str,
    scorecard: Scorecard,
) -> Experiment
```

**What it does:**
Records the scoring output. Sets `experiment.scorecard_id = scorecard.id` and propagates `experiment.passed = scorecard.passed`. This is the only method that sets `experiment.passed`.

**Accepts:**
- `experiment_id` — must be non-empty.
- `scorecard` — a `Scorecard` instance.

**Validation:**
- `experiment_id` is non-empty.
- Experiment exists in the store.
- Experiment status is `RUNNING`.
- `experiment.backtest_result_id` is not `None`. A scorecard cannot be attached before a backtest result (enforces pipeline order).
- `experiment.scorecard_id` is currently `None`. Re-attaching raises `ValueError`.
- `scorecard.backtest_result_id == experiment.backtest_result_id`. Confirms the scorecard was produced from this experiment's backtest, not someone else's.

**Returns:** The updated `Experiment` with `scorecard_id` and `passed` set.

**Saves:** Yes.

---

### 4.8 `finalize_experiment`

```
finalize_experiment(
    experiment_id: str,
    *,
    notes: Optional[str] = None,
    next_steps: Optional[str] = None,
) -> Experiment
```

**What it does:**
Marks the experiment as complete. Sets `status = COMPLETED`, `completed_at = datetime.now(UTC)`. Appends `notes` to `experiment.human_notes` and sets `experiment.next_steps`.

**Accepts:**
- `experiment_id` — must be non-empty.
- `notes` — optional human annotation appended to `experiment.human_notes`.
- `next_steps` — optional note on what to try in the next experiment. Stored in `experiment.next_steps`.

**Validation:**
- `experiment_id` is non-empty.
- Experiment exists in the store.
- Experiment status is `RUNNING`. Finalizing a `COMPLETED` or `FAILED` experiment raises `ValueError`.
- `experiment.scorecard_id` is not `None`. Finalizing without a scorecard raises `ValueError` — the full pipeline must be complete. (The path for a pipeline that never reached scoring is `fail_experiment`.)

**Returns:** The updated `Experiment` with `status=COMPLETED`.

**Saves:** Yes.

---

### 4.9 `fail_experiment`

```
fail_experiment(
    experiment_id: str,
    *,
    stage: str,
    reason: str,
) -> Experiment
```

**What it does:**
Marks the experiment as failed at a specific pipeline stage. Sets `status = FAILED`, `completed_at = datetime.now(UTC)`, `experiment.failure_stage = stage`, `experiment.failure_reason = reason`.

This method exists for any pipeline failure: code that won't validate, a backtest that crashes, a data load that fails, a manual decision to abandon the experiment. Any `RUNNING` experiment can be failed at any point — you do not need to have attached a strategy first.

**Accepts:**
- `experiment_id` — must be non-empty.
- `stage` — plain-English label for where the failure occurred. Recommended values (enforced by convention, not enum, in Phase 1C): `"code_generation"`, `"code_validation"`, `"backtesting"`, `"scoring"`, `"manual"`. Stored in `experiment.failure_stage`.
- `reason` — non-empty description of what went wrong. Stored in `experiment.failure_reason`. This is the field the learning loop mines for failure patterns — be specific.

**Validation:**
- `experiment_id` is non-empty.
- Experiment exists in the store.
- Experiment status is `RUNNING`. Failing an already-terminal experiment raises `ValueError`.
- `stage` is non-empty after strip.
- `reason` is non-empty after strip.

**Returns:** The updated `Experiment` with `status=FAILED`.

**Saves:** Yes.

---

### 4.10 `load_experiment`

```
load_experiment(experiment_id: str) -> dict
```

**What it does:**
Returns the raw metadata dict for the given experiment ID. Delegates directly to `ExperimentStore.load_experiment`.

**Returns:** A plain `dict` (the deserialized `metadata.json`). In Phase 1C, this is a dict, not a typed `Experiment` object. Full deserialization back to a typed model is a Phase 2 enhancement.

**Raises:**
- `ValueError` if `experiment_id` is empty.
- `FileNotFoundError` if no experiment exists for that ID.

**Saves:** No.

---

### 4.11 `list_experiments`

```
list_experiments() -> list[str]
```

**What it does:**
Returns sorted IDs of all stored experiments. Delegates directly to `ExperimentStore.list_experiments`.

**Returns:** A sorted `list[str]` of experiment IDs. Empty list if none exist.

**Saves:** No.

---

## 5. Internal: Loading an Experiment for Mutation

Every `attach_*`, `finalize_experiment`, and `fail_experiment` method must load the current state of the experiment, mutate it in memory, and save it back. Since `ExperimentStore.load_experiment` returns a `dict`, the manager needs a private method to reconstruct an `Experiment` object from that dict.

### `_load_as_experiment(experiment_id: str) -> Experiment`

Private. Not part of the public API.

**Reconstruction logic for `Experiment` fields:**

| Field | Dict key | Conversion |
|---|---|---|
| `id` | `"id"` | str, no conversion |
| `name` | `"name"` | str |
| `hypothesis_id` | `"hypothesis_id"` | str |
| `spec_id` | `"spec_id"` | str |
| `created_at` | `"created_at"` | `datetime.fromisoformat(value)` |
| `completed_at` | `"completed_at"` | `datetime.fromisoformat(value)` if not None, else None |
| `status` | `"status"` | `ExperimentStatus(value)` |
| `strategy_id` | `"strategy_id"` | str or None |
| `backtest_result_id` | `"backtest_result_id"` | str or None |
| `scorecard_id` | `"scorecard_id"` | str or None |
| `parent_experiment_id` | `"parent_experiment_id"` | str or None |
| `child_experiment_ids` | `"child_experiment_ids"` | list[str] |
| `passed` | `"passed"` | bool or None |
| `failure_stage` | `"failure_stage"` | str or None |
| `failure_reason` | `"failure_reason"` | str or None |
| `human_notes` | `"human_notes"` | str or None |
| `tags` | `"tags"` | list[str] |
| `next_steps` | `"next_steps"` | str or None |
| `source_note_ids` | `"source_note_ids"` | list[str] (new field, default []) |

This reconstruction is scoped to `Experiment` only — it does not deserialize the nested pipeline objects (`BacktestResult`, `Scorecard`, etc.). Those are stored separately or referenced by ID.

The `Experiment` dataclass `__post_init__` runs on construction. The reconstruction must pass all required fields so validation passes. The manager passes the stored `id` directly (bypassing the `uuid.uuid4()` default) and the stored `created_at` (bypassing the `datetime.now` default) by setting them explicitly after construction, or by passing them as constructor arguments.

**Implementation note:** Since `id` and `created_at` have `default_factory` values, the constructor will auto-generate them if not overridden. To reconstruct a saved experiment, the reconstructed object must have the stored `id` set. The cleanest approach is to construct the `Experiment` with all fields passed explicitly rather than relying on defaults.

---

## 6. Error Cases

| Situation | Exception | Message guidance |
|---|---|---|
| `experiment_id` is empty or whitespace | `ValueError` | `"experiment_id cannot be empty"` |
| Experiment not found in store | `FileNotFoundError` | `"Experiment '{id}' not found"` |
| Experiment is not `RUNNING` | `ValueError` | `"Experiment '{id}' is {status}, expected RUNNING"` |
| Strategy already attached | `ValueError` | `"Experiment '{id}' already has strategy_id={existing_id}"` |
| Backtest result already attached | `ValueError` | `"Experiment '{id}' already has backtest_result_id={existing_id}"` |
| Scorecard already attached | `ValueError` | `"Experiment '{id}' already has scorecard_id={existing_id}"` |
| Attaching backtest before strategy | `ValueError` | `"Cannot attach BacktestResult: no strategy_id on experiment '{id}'"` |
| Attaching scorecard before backtest | `ValueError` | `"Cannot attach Scorecard: no backtest_result_id on experiment '{id}'"` |
| Finalizing without scorecard | `ValueError` | `"Cannot finalize experiment '{id}': no scorecard attached"` |
| `strategy.spec_id` mismatch | `ValueError` | `"strategy.spec_id '{s}' does not match experiment.spec_id '{e}'"` |
| `result.strategy_id` mismatch | `ValueError` | `"result.strategy_id '{s}' does not match experiment.strategy_id '{e}'"` |
| `result.spec_id` mismatch | `ValueError` | `"result.spec_id '{s}' does not match experiment.spec_id '{e}'"` |
| `scorecard.backtest_result_id` mismatch | `ValueError` | `"scorecard.backtest_result_id '{s}' does not match experiment.backtest_result_id '{e}'"` |
| `hypothesis.id` mismatch | `ValueError` | `"hypothesis.id '{h}' does not match experiment.hypothesis_id '{e}'"` |
| `spec.id` mismatch | `ValueError` | `"spec.id '{s}' does not match experiment.spec_id '{e}'"` |
| Attaching a strategy with non-PASSED validation | `ValueError` | `"GeneratedStrategy.validation_status is {status}, expected PASSED"` |
| Attaching a BacktestResult with non-None error | `ValueError` | `"BacktestResult has error='{err}': use fail_experiment instead"` |
| `fail_experiment` with empty stage | `ValueError` | `"stage cannot be empty"` |
| `fail_experiment` with empty reason | `ValueError` | `"reason cannot be empty"` |
| Duplicate research note | `ValueError` | `"ResearchNote '{id}' is already attached to experiment '{exp_id}'"` |

All validation errors use the actual IDs in the message to make debugging fast. Never raise a generic `"IDs do not match"` message.

---

## 7. Save Behaviour Summary

| Method | Saves? | What changes |
|---|---|---|
| `create_experiment` | Yes | New experiment written |
| `attach_research_note` | Yes | `source_note_ids` updated |
| `attach_hypothesis` | **No** | Guard only, no state change |
| `attach_strategy_spec` | **No** | Guard only, no state change |
| `attach_generated_strategy` | Yes | `strategy_id` set |
| `attach_backtest_result` | Yes | `backtest_result_id` set |
| `attach_scorecard` | Yes | `scorecard_id` and `passed` set |
| `finalize_experiment` | Yes | `status`, `completed_at`, `human_notes`, `next_steps` set |
| `fail_experiment` | Yes | `status`, `completed_at`, `failure_stage`, `failure_reason` set |
| `load_experiment` | No | Read-only |
| `list_experiments` | No | Read-only |

---

## 8. What ExperimentManager Must Not Do

These responsibilities belong to other modules. The manager must not reach into them.

| Must not do | Belongs in |
|---|---|
| Execute backtests or simulate trades | `src/backtesting/` |
| Generate strategy code | `src/strategies/`, future LLM integration |
| Score a backtest result | `src/scoring/` |
| Read or write `ResearchNote`, `Hypothesis`, or `StrategySpec` JSON | Future dedicated stores |
| Call any external API | `src/utils/` API clients |
| Decide whether a strategy passed or failed | `Scorecard` (propagated via `attach_scorecard`) |
| Store `BacktestResult`, `Scorecard`, or `GeneratedStrategy` objects directly | Only `Experiment` is stored here |
| Archive or delete experiments | Not in Phase 1C scope |
| Mutate the artifacts passed to it | `ResearchNote`, `Hypothesis`, `StrategySpec`, `GeneratedStrategy`, `BacktestResult`, `Scorecard` are never modified |

---

## 9. Constructor and Dependency Injection

```
ExperimentManager(store: ExperimentStore)
```

The manager receives an `ExperimentStore` instance at construction. It does not construct one internally. This makes it testable with any store (including one pointed at `tmp_path`).

```python
# Production
store = ExperimentStore(base_dir="experiments")
manager = ExperimentManager(store=store)

# Test
store = ExperimentStore(base_dir=tmp_path / "experiments")
manager = ExperimentManager(store=store)
```

---

## 10. Phase 1C Implementation Checklist

Work in this order. Each step is independently testable.

### Step 1 — Model update

- [ ] Add `source_note_ids: list[str] = field(default_factory=list)` to `Experiment` in `src/core/models.py`
- [ ] Verify `tests/test_models.py` still passes (field has a default so no test changes needed)
- [ ] Verify `tests/test_experiment_store.py` still passes (serialization picks up the new field automatically)

### Step 2 — Create `src/database/experiment_manager.py`

- [ ] Define `ExperimentManager` class with `__init__(self, store: ExperimentStore)`
- [ ] Implement private `_load_as_experiment(self, experiment_id: str) -> Experiment`
- [ ] Implement `create_experiment`
- [ ] Implement `attach_hypothesis` (guard, no save)
- [ ] Implement `attach_strategy_spec` (guard, no save)
- [ ] Implement `attach_generated_strategy` (mutation + save)
- [ ] Implement `attach_backtest_result` (mutation + save)
- [ ] Implement `attach_scorecard` (mutation + save)
- [ ] Implement `attach_research_note` (mutation + save)
- [ ] Implement `finalize_experiment` (terminal transition)
- [ ] Implement `fail_experiment` (terminal transition)
- [ ] Implement `load_experiment` (delegates to store)
- [ ] Implement `list_experiments` (delegates to store)

### Step 3 — Export

- [ ] Export `ExperimentManager` from `src/database/__init__.py`

### Step 4 — Tests (`tests/test_experiment_manager.py`)

Tests use `tmp_path` and a real `ExperimentStore`. No mocking.

**Happy-path tests:**
- [ ] `create_experiment` returns an Experiment with `status=RUNNING`
- [ ] Created experiment is persisted (verify via `store.experiment_exists`)
- [ ] `attach_generated_strategy` sets `strategy_id` and persists
- [ ] `attach_backtest_result` sets `backtest_result_id` and persists
- [ ] `attach_scorecard` sets `scorecard_id` and `passed=scorecard.passed` and persists
- [ ] `finalize_experiment` sets `status=COMPLETED`, `completed_at` not None, persists
- [ ] `fail_experiment` sets `status=FAILED`, `failure_stage`, `failure_reason`, persists
- [ ] `load_experiment` returns dict with correct `id` field
- [ ] `list_experiments` returns created experiment IDs
- [ ] `attach_research_note` appends to `source_note_ids`, no duplicates
- [ ] `attach_hypothesis` returns experiment unchanged when IDs match
- [ ] `attach_strategy_spec` returns experiment unchanged when IDs match
- [ ] Full pipeline: create → attach strategy → attach backtest → attach scorecard → finalize

**Error-case tests:**
- [ ] `attach_generated_strategy` raises on non-RUNNING status
- [ ] `attach_generated_strategy` raises on `spec_id` mismatch
- [ ] `attach_generated_strategy` raises when already attached
- [ ] `attach_generated_strategy` raises when `validation_status != PASSED`
- [ ] `attach_backtest_result` raises when no strategy attached yet
- [ ] `attach_backtest_result` raises on `strategy_id` mismatch
- [ ] `attach_backtest_result` raises on `spec_id` mismatch
- [ ] `attach_backtest_result` raises when `result.error is not None`
- [ ] `attach_scorecard` raises when no backtest attached yet
- [ ] `attach_scorecard` raises on `backtest_result_id` mismatch
- [ ] `finalize_experiment` raises when no scorecard attached
- [ ] `finalize_experiment` raises on non-RUNNING status
- [ ] `fail_experiment` raises on non-RUNNING status
- [ ] `fail_experiment` raises on empty stage
- [ ] `fail_experiment` raises on empty reason
- [ ] `attach_hypothesis` raises when `hypothesis.id != experiment.hypothesis_id`
- [ ] `attach_strategy_spec` raises when `spec.id != experiment.spec_id`
- [ ] `attach_research_note` raises on duplicate note
- [ ] `load_experiment` raises `FileNotFoundError` for unknown ID
- [ ] All methods raise `ValueError` on empty `experiment_id`

### Step 5 — Run full suite

```bash
pytest tests/ -v
ruff check src/ tests/
```

All 61 existing tests must continue to pass. New tests target ExperimentManager only.
