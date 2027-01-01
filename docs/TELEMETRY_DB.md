# Token Telemetry DB — design

Build `2026-12-17.4-telemetry-book-sections` (DB introduced in
`2026-12-17.1-telemetry-db`). Fully local, SQLite stdlib only
(`sqlite3`), no cloud, no API keys, no prompt/response text stored.

## Where it lives

`web-data/telemetry.db` (plus transient `-wal`/`-shm` sidecars). Because
it is under `web-data`, it survives zip code updates that preserve
`.venv`/`web-data`, exactly like jobs and checkpoints. It is **not**
shipped in the zip; it is created on the Mac on first use. CLI runs use
`--telemetry-db` (default `web-data/telemetry.db` relative to the
working folder) and `--job-id` (default: derived from the output
folder, stable across Resume).

The DB is the authoritative store. The previous build's per-book
`token_usage.json` in each checkpoint folder remains as fallback/cache,
dual-written on every call.

## ER overview

```
books (1) ──< runs (1) ──< llm_calls >── (1) books
books (1) ──< llm_calls
books (1) ──< imports          (exactly-once JSON import markers)
books (1) ──< daily_rollups    (maintained aggregate, same transaction)
schema_migrations              (schema versioning)
views: v_book_token_totals, v_library_token_totals,
       v_model_token_totals, v_stage_token_totals, v_daily_token_totals
```

## Tables

### `books` — job/book dimension
`job_id` PK, `title`, `source_type` (upload/url/website/youtube/import),
`source_language`, `conversion_mode` (book/telugu-text), `status`
snapshot, `recorded` (0 = processed before tracking / never run under
tracking → UI shows **Not recorded**, never an invented number),
`history_complete` (0 = tracking started mid-book → UI says "since
tracking started"), `tracking_since_build`, `created_at`,
`first_seen_at`, `last_seen_at`, `checkpoint_dir`.

### `runs` — one row per pipeline/chat session
`run_id` PK (uuid), `job_id` FK, `started_at`, `finished_at` (NULL
while running), `status` (running/done/interrupted/failed), `build`,
`operation` (process/regenerate-bhavam/regenerate-images/chat),
`preset`, `main_model`, `correction_model`, `quality_model`,
`review_model`, `vision_model`, `backend`, `workers`.

### `llm_calls` — append-only usage events
`id` PK, `event_uuid` UNIQUE (idempotency: recording the same response
twice is a no-op), `ts` (local ISO with offset), `day` (generated,
stored, `substr(ts,1,10)`), `job_id` FK, `run_id` FK nullable,
`book_title` snapshot, `category` (`translation`|`chat`, CHECK),
`stage` (generation/correction/review/quality_rerun/vision_ocr/
ocr_correction/image_prompts/bhavam_regeneration/chat/…), `model`,
`backend` (ollama/llamacpp), `prompt_tokens`, `output_tokens`,
`total_tokens` (generated stored column = prompt+output, so it can
never disagree), `call_count` (1 for events; >1 only for imported
aggregates), `duration_seconds` (wall), `eval_seconds` (provider),
`status` (success/empty/truncated/imported), `attempt`, `unit_type`
(page/verse/paragraph/chat), `unit_ref` (page number / verse id),
`build`, `source` (`event`|`json_import`|`json_reconcile`, CHECK).

Only usage-bearing responses are recorded (Ollama
`prompt_eval_count`/`eval_count`, llama.cpp `usage`), including
empty/truncated replies that are then retried — those tokens were
really spent. Requests that fail before a usage response (HTTP error,
repeat-limit abort, network) report no usage and are **not estimated**.

### `imports` — exactly-once import markers
`import_id` PK, `job_id` FK, `source_kind` (`token_usage_json`),
`source_path`, `source_hash` (SHA-256 of the aggregate content),
`imported_at`, `build`, `rows_imported`, `calls_imported`,
`total_tokens`, UNIQUE(`job_id`,`source_kind`,`source_hash`).

### `daily_rollups` — maintained daily aggregate
PK (`day`,`job_id`,`category`,`stage`,`model`,`backend`,`source`),
`calls`, `prompt_tokens`, `output_tokens`, `total_tokens`,
`eval_seconds`, `updated_at`. Updated in the same transaction as each
`llm_calls` insert, so rollups can never drift from events.

### `schema_migrations`
`version` PK, `applied_at`, `description`. Migrations run in a
transaction on open; re-opening is idempotent.

## Indexes
`llm_calls(job_id, category, ts)`, `llm_calls(model, category, day)`,
`llm_calls(stage, category, day)`, `llm_calls(day, category)`,
`llm_calls(run_id)`, `runs(job_id, started_at)`,
`daily_rollups(day, category)`, plus UNIQUE(`event_uuid`).

## Views / query helpers (`telemetry.py`)
- `v_book_token_totals` → `book_totals(job_id)`, `book_snapshot(job_id)`
  (token_usage.json-shaped payload for cards/Progress/report)
- `v_library_token_totals` → `library_totals()`
- `v_model_token_totals` / `v_stage_token_totals` → `by_model()`,
  `by_stage()` (optionally per book)
- `v_daily_token_totals` (over rollups) → `daily(days)`, `today_totals()`
- `summary()` → Settings payload (library, today, by model/stage,
  daily, books tracked/partial, DB size, schema, integrity)
- `tokens_per_unit(job_id, units)` → tokens per verse/page/paragraph
- `export_csv()` / `export_json()` → Settings export (editor/admin)

Example SQL:

```sql
-- Translation tokens per book
SELECT job_id, total_tokens, calls FROM v_book_token_totals
WHERE category='translation' ORDER BY total_tokens DESC;
-- Tokens today by model
SELECT model, SUM(total_tokens) FROM llm_calls
WHERE day=date('now','localtime') GROUP BY model;
-- Tokens per verse for one book (4137 verses)
SELECT total_tokens/4137.0 FROM v_book_token_totals
WHERE job_id=? AND category='translation';
```

## Migration from `token_usage.json` (build 2026-12-16.1)
On Web UI startup, pipeline start, chat, and lazily on book-card read,
an existing JSON aggregate is imported **exactly once**:

- First sight: aggregate becomes flagged `source='json_import'` rows,
  one per category×model with `call_count` = aggregate calls and
  `stage='json_import_aggregate'`. The JSON stored only model and
  stage marginals, never their joint distribution, so imported rows
  do not invent a model×stage split; they are never disguised as
  individual events. `history_complete` is preserved.
- Same aggregate again: import marker hash matches → no-op.
- JSON total later grows beyond DB total (a DB write failed while the
  JSON cache succeeded): only the delta is added as
  `source='json_reconcile'` rows. Live events are never double-counted
  because the delta is computed against existing DB rows per
  category×model.
- Books with no JSON and no DB history: `recorded=0` → **Not
  recorded**. Old run logs recorded output tokens only, never prompt
  tokens, so no honest backfill exists.

New calls dual-write DB first, then JSON cache. Reused checkpoints
make no LLM call and add nothing. Chat is `category='chat'` and never
inflates translation totals. Scanned Text-PDF jobs record only their
optional OCR-correction calls, labelled as such in the UI.

## Concurrency & failure modes
- WAL journal, `foreign_keys=ON`, `busy_timeout=5000`,
  `synchronous=NORMAL`, `wal_autocheckpoint=256`.
- One process-wide lock per DB path serialises writers from parallel
  verse workers, pipeline tracker, chat tracker and UI reads;
  `event_uuid` UNIQUE makes retries idempotent.
- Accounting never breaks processing: every recording path is wrapped;
  if the DB cannot be opened, `available=False` and the JSON cache
  alone carries totals.
- Corrupt DB: `PRAGMA integrity_check` on open; on failure the file
  (and `-wal`/`-shm`) is quarantined by rename to
  `telemetry.db.corrupt-<timestamp>` — never deleted — a fresh DB is
  created, and per-book JSON aggregates are re-imported. Checkpoints
  are untouched. The pipeline log names the quarantined file.
- Stop/Resume/restart: totals are cumulative in DB + JSON; a run row
  left `running` by a crash honestly shows the interrupted session.

## Retention & storage estimate
Append-only by design; no automatic deletion (token history is the
point). Daily rollups keep summary queries O(days), not O(calls), so
old events could be archived later without changing totals — not done
automatically.

Measured on this build (synthetic, 4,000 generation events with unit
refs, after WAL checkpoint): empty DB ≈ 150 KB (schema+indexes);
≈ **0.5 KB per recorded call** including indexes and rollups. A
4,137-verse book at ~1–3 calls/verse plus correction ≈ 5k–15k calls
≈ **3–8 MB**. A library of 100 such books stays well under 1 GB.
The `-wal` sidecar is bounded by autocheckpoint (~1 MB).

Backup: the Settings backup ZIP already includes `web-data`
(including `telemetry.db`); CSV/JSON export is in
Settings → Token telemetry (editor/admin). For a file-level copy, stop
the server first or copy `telemetry.db` together with `-wal`.

## Privacy
No prompt text, no response text, no source text, no access codes.
Stored: counts, timestamps, book title snapshot, job/run ids, stage,
model/backend names, unit references (page number / verse id), timing,
status, build. Everything stays on the Mac; export is editor/admin
only because it contains every book title.


## Telemetry page (build 2026-12-17.4)

**Telemetry** is a separate side-menu page in the Web UI (not part of
Progress; also linked from
**Settings → Token telemetry** and from the **View telemetry** link on
My Books cards / Progress, which opens it filtered to that book).

- Compact library summary cards, then one visual section/card per
  book: cover thumbnail when available, status/source, big translation
  total, library share, prompt/output bar, calls, average/call, output
  tokens/sec, last used, history label, by-stage mini bars, model
  chips, daily sparkline (last 30 recorded days) and separate chat
  subtotal. Search book sections; sort by tokens/recent/name; expand a
  section for its recent runs/calls or open full filtered detail.
  The viewer payload carries this as `book_sections` (grouped SQL for
  translation/chat/stage/model/daily/recent calls; `book_sort` param).
- Filters/export are collapsed below the book sections
  (server-side SQL aggregation): date range
  today/7d/30d/all/custom, book, model, stage, category
  translation/chat/all, status, and search over book title / unit
  type+ref / model / stage. Invalid values return HTTP 400.
- Library charts/tables are collapsed below the book sections.
  Charts are inline SVG/CSS (no CDN): daily prompt-vs-output stacked
  bars, by-model and by-stage horizontal stacked bars, with
  tooltips/accessible labels. Clicking a day/model/stage/book filters
  the whole viewer; selecting a book shows a book-detail summary and
  filters daily/model/stage/runs/recent calls to it.
- Tables: by book (Not recorded / since-tracking-started history
  label preserved), by model, by stage, runs, and recent LLM calls
  (time, book, stage/unit, model, prompt/output/total, duration,
  status), paginated (page size capped at 100) and sortable by
  time/total/prompt/output/duration (whitelisted columns only).
- API: `GET /api/telemetry/viewer` (one filtered payload),
  `/api/telemetry/calls`, `/api/telemetry/books`,
  `/api/telemetry/runs`, and `/api/telemetry?<filters>`; unfiltered
  `/api/telemetry` keeps the Settings summary shape. Export honours
  the same filters: `/api/telemetry/export.csv?<filters>` and
  `export.json?<filters>`.
- Roles: the viewer is read-only, so view-only family access may see
  aggregates and recent-call metadata (no prompt/response text exists
  in the DB); CSV/JSON export stays editor/admin only, like backup.
- Auto-refresh toggle re-queries every 10 seconds while a job is
  running and the viewer is open. Empty DB / no matching calls /
  Not-recorded books show explicit empty states, never invented zeros
  presented as history.
