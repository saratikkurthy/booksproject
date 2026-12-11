# Design — Fully Local Sanskrit/Hindi → Telugu Book

## Principles

1. **Fully local, enforced in code.** OCR (Tesseract), transliteration
   (deterministic table), language work (Ollama/llama.cpp on localhost),
   images (diffusers). `Config.validate()` and the LLM client refuse any
   non-localhost LLM URL. No API keys anywhere; only one-time downloads.
2. **Never translate garbled OCR blindly.** Raw OCR is saved, then a separate
   local-LLM correction pass is saved separately, then segmentation.
3. **Nothing silently dropped or invented.** Unreadable verses are marked in
   place; failed verses/images are marked/logged; counts are reported.
4. **DOCX first, PDF via LibreOffice.** Correct Telugu shaping. ReportLab is
   not used.
5. **Checkpoint after every unit; resume, never restart.**

## Architecture

| Module | Responsibility |
|---|---|
| `cli.py` / `config.py` | All command-line options; localhost enforcement |
| `pdf_pages.py` | 300-DPI rendering (PyMuPDF), digital-text detection, deskew (OpenCV if present), denoise, contrast, margin crop, 2-page-spread split at the gutter, Tesseract `san+hin` CLI |
| `segmentation.py` | Chapters from adhyaya/sarga/parichheda/khanda/kanda headings; verses on `॥ n ॥` / `\|\| n \|\|`; Hindi prose kept as segments; unreadable marked |
| `transliteration.py` | Deterministic Devanagari→Telugu table (vowels, consonants, matras, virama, anusvara/visarga/candrabindu, nukta, digits, ॐ); danda and line structure preserved |
| `llm.py` | Ollama `/api/chat` and llama.cpp `/v1/chat/completions`, stdlib only, retries, uniform 8192-token context to avoid Ollama model reloads, model keep-alive, token/timing stats, JSON extraction/salvage, model-memory estimate + fit warning |
| `prompts.py` | Separate versioned prompts: OCR correction (changed-line edits with full-page fallback), edit-only verse correction, indexed pratipadartha JSON, syntax/context-aware tatparyam, summary (simple + longer), image scene, caption |
| `generation.py` | Per-field generation with validation and re-ask: validated token edits, complete pratipadartha token coverage, anti-tautology/grammar-label checks, tatparyam word-list rejection, vivaranam length + anti-copy checks, detailed bhavam floor (≥40 words, ≥1.8× tatparyam, ≥ vivaranam) with best-effort fallback |
| `images.py` | diffusers presets (Z-Image-Turbo default, FLUX.2-klein, Qwen-Image, SDXL, custom), MPS bf16 DiT/fp16 SDXL routing, Hindu-authentic miniature style/prompts, negative prompt only where supported, atomic save, failure-isolated |
| `docx_book.py` | Title/draft notice, real TOC field + bookmark hyperlinks, chapter/verse headings, required per-verse order, Telugu complex-script fonts, footer page numbers, LibreOffice conversion, PDF-outline page extraction |
| `checkpoint.py` | Atomic writes, streamed SHA-256 for 100+ MB inputs, stage fingerprints, failure registry |
| `pipeline.py` | Orchestration, progress + `run.log`, two-pass TOC page numbers, run report |
| `check_setup.py` | `--check`: packages, tesseract langs, LibreOffice, fonts, local model present, memory fit, output writable |
| `web.py` | Local web UI + chatbot (stdlib HTTP server, 127.0.0.1): local PDF upload or URL/archive.org resolution + download progress, job queue (one heavy job at a time), SSE live progress/log/stages, verse browser, downloads, resume/delete, retrieval-grounded chat over processed verses/pages with sources |

## Checkpoint / fingerprint design

One global fingerprint would be too blunt (changing the model would throw
away good OCR). Instead each stage is guarded by its own fingerprint:

- **Raw OCR:** input SHA-256 + pages + DPI + preprocessing version + split
  mode + OCR langs.
- **Correction:** raw-text hash + correction on/off + model + prompt version.
- **Verse fields:** verse text + model/backend + prompt version + summary
  target. Fields checkpoint individually, so a crash after pratipadartha
  does not redo pratipadartha.
- **Image:** tatparyam/summary (scene) + image model + size + style.

A mismatch logs `checkpoint ignored …` and reprocesses that unit; old and
new results are never mixed. `--no-resume` archives the checkpoint folder.
`--retry-failed` reprocesses failed units plus unfinished ones, reusing
everything completed. All writes are temp-file + rename, so `Ctrl+C` or a
crash cannot leave a half-written checkpoint that looks complete.

## Clickable TOC with correct page numbers

- DOCX contains a real `TOC \o "1-1" \h \z \u` field (chapters, hyperlinked)
  with placeholder entries that are internal hyperlinks to chapter bookmarks,
  chapter titles including verse ranges, and `updateFields` on open.
- LibreOffice conversion turns headings into PDF bookmarks and preserves
  internal links.
- The pipeline reads chapter pages from the first PDF's outline, rebuilds the
  DOCX with those page numbers in the TOC entries, and reconverts. Layout is
  unchanged (same TOC lines), so pagination — and therefore the numbers —
  stays correct. If outline extraction is unavailable, it logs that the TOC
  field should be updated in Word; PDF links/bookmarks still work.

## Failure model

| Failure | Behaviour |
|---|---|
| Page render/OCR | Marked unreadable, logged, continue; `--retry-failed` |
| OCR correction | Falls back to raw OCR, marked in failures, continue |
| Pratipadartha/tatparyam/summary | Re-ask up to 3–4 times (JSON/Telugu/length validation), then verse marked failed in book, continue |
| Summary not longer | Regenerated/extended with explicit word target; violation reported if it still fails |
| Image backend/model/generation | Skip image, log, continue; never fail the book |
| LLM unreachable / model missing | Fail fast before the long run with `ollama pull …` guidance |
| Non-local LLM URL | Refused |
| Interrupt (`Ctrl+C`) | Exit 130, checkpoint intact, resume hint printed |

## Requirement map

1. **Input:** scanned image PDFs, skew/noise/low contrast/spreads/large
   books, page ranges, digital PDFs via text layer. ✔
2. **Pipeline:** render→OCR→correction→segmentation→transliteration→
   pratipadartha→tatparyam→longer summary→images→assembly. ✔
3. **Output:** DOCX + PDF, required order, clickable TOC, Telugu shaping via
   DOCX-first/LibreOffice, Telugu font, draft labelling, honest counts. ✔
4. **Resume:** per-unit atomic checkpoints, fingerprint guard, partial
   failures, retry mode, progress + run log. ✔
5. **Local LLM:** Ollama/llama.cpp only, Qwen2.5-32B Q4 default / 14B option,
   separate prompts, chunking, retries, structured JSON validation, no keys. ✔
6. **Local images:** diffusers presets, dedicated cover + scene image about every 12 verses,
   cached, configurable, skip-on-failure; Web UI Regenerate images reuses text checkpoints. ✔
7. **Configuration:** all listed CLI options incl. `--check`, `--ocr-only`. ✔
8. **Quality gates:** `--sample`/`--pages`, verse-count report, summary-length
   check, resume test in unit tests, visual sample builder script. ✔
9. **Environment:** M2 Max / 64 GB defaults, memory-fit warning, overnight-run
   progress/checkpointing, offline at runtime. ✔

Relationship to `make_telugu_book` v3 / `hindi_sanskrit_to_telugu.py` v6:
this is a from-scratch implementation of the same foundation (OCR,
transliteration, DOCX-first PDF, fingerprint checkpoints) with cloud engines
replaced by local LLM + local images, plus pratipadartha→tatparyam→
longer-summary layering and clickable TOC.

## Token-diet speed pack (prompt version 4)

No required stage is removed. The pack reduces tokens generated:

- OCR correction returns only compact token edits
  [line, original, corrected] as JSON, capped at 300 output tokens
  / 30 edits, temperature 0, JSON-schema structured output;
  unchanged text is copied locally byte-identically. Bounded: one
  call per page normally -- truncated replies salvage complete
  edits and are accepted, invalid edits are skipped and accepted,
  neither retries; split retry only for malformed JSON with zero
  salvage or repeat-limit recovery. There is no
  full-page rewrite fallback. Existing deletion/unreadable
  guardrails apply, and the prompt version/fingerprint is unchanged
  so completed correction checkpoints are reused on Resume.
- Pratipadartha returns compact `[word, meaning]` JSON pairs instead of
  repeating object keys for every word, in small (~140-char) chunks.
  A chunk whose reply hits the 900-token cap or arrives as truncated
  JSON is split and redone rather than salvaged, so tail words are not
  silently dropped; salvage remains only for a chunk too small to split.
- Prompts send a verse in one script where sufficient instead of both
  Devanagari and Telugu.
- One uniform 8192-token context is used for every call. Alternating
  context sizes between stages makes Ollama reload the 32B model
  repeatedly and can make processing much slower; Ollama also keeps
  the model resident for 30 minutes between calls.
- Vivaranam targets about 30% more words than tatparyam (still checked
  strictly longer) instead of about 50% more.
- Identical corrected pages and identical verse segments are reused
  within a run by their existing fingerprints.
- Correction and verse-generation logs include output tokens and
  tokens/sec when the local server reports timing.

Because prompts changed, the prompt-version fingerprint intentionally
invalidates old correction/generation checkpoints; raw OCR checkpoints
are reused. Judge speed and quality on the sample before a full book.

## Parallel local-LLM processing

OCR correction pages and verse-generation tasks are independent units, so
the pipeline processes them with a configurable thread pool (default 8,
effective concurrency capped at 8) while preserving page/verse order in
the final book. Real-book prompts made Ollama return HTTP 500 at 16/64
workers despite synthetic short-prompt benchmarks favouring 64. An
Ollama HTTP 5xx/network failure is a circuit breaker: queued groups are
cancelled/stopped, unfinished pages/verses are not marked failed, and
Resume continues from checkpoints after Ollama is restarted.
Identical correction fingerprints and identical verse fingerprints are
grouped so duplicates are generated once. Checkpoint failure records,
run logging, and LLM token statistics are thread-safe; per-thread LLM
stats prevent one worker's truncated reply or token count being
attributed to another. Progress is based on completed-unit counts, not
the index of whichever parallel verse started most recently.

True inference parallelism also requires the local server to accept
concurrent requests: Ollama needs `OLLAMA_NUM_PARALLEL` set to at least
the selected worker count before it is restarted. Each slot consumes
additional KV-cache memory at the uniform 8192-token context, so the
realistic benchmark script measures complete verse tasks at worker counts
up to the cap; do not raise the cap until realistic and real-book runs
prove a higher setting stable.


## YouTube source (2026-12-08)

`youtube.py` is the only module that talks to YouTube, and only for the
exact URL the user pasted (host/id validated; lookalike/private/local
hosts rejected). yt-dlp (Python API preferred, CLI fallback) fetches
metadata/audio, or captions only when the Advanced fast-path option is
on (default is audio transcription, per Sarat). Local transcription
prefers mlx-whisper on Apple Silicon, then faster-whisper, then
openai-whisper; model selectable with first-download size labels.
Audio is split by ffmpeg into 10-minute chunks; metadata, audio,
chunks and per-chunk transcripts are checkpointed under
`checkpoint/youtube/<video-id>/` with fingerprints (engine/model/
language), so Resume reuses download/transcript and the pipeline
reuses finished paragraph translations. Sample mode transcribes only
the first N minutes of the first video. Segmentation: YouTube
chapters, else time sections; playlist = chapter per video with
failed videos kept as honest gap chapters. Paragraphs carry
timestamps/deep links; prose translation is used for every spoken
language, including Sanskrit and Telugu. Transcription quality:
default model Large v3 (recommended for Indic/singing/music; Turbo
is the faster clear-speech option); when title/metadata or the
user's Source language names a language, Whisper is forced to it
(never auto-detect) with an initial prompt built only from the
language lead-in plus title/channel keywords, temperature 0 and
beam search where the engine supports them (options are
signature-filtered per engine: mlx/faster/openai). Segment text is
stripped of replacement/control characters and foreign-script
(Cyrillic/Greek/etc.) gibberish tokens. On Resume a checkpointed
chunk that looks garbled (replacement chars, mixed/foreign
scripts, repetition loop, orthographically invalid Telugu words)
is re-transcribed reusing the downloaded audio, and paragraphs/
introduction redo while images are reused; clean chunks are reused
even across the settings change. Telugu paragraphs then get a
constrained LLM proofread (spelling/punctuation only, same
length/meaning, length+similarity validated, original kept on
failure; Web UI toggle, default on) instead of a rewrite. Cooperative stop is checked during fetch/transcription/
generation/images. Pre-check uses metadata only.

One-click setup (`youtube_setup.py`, Settings & Access → Setup
status → Install YouTube tools) is localhost/admin only; remote
editor/viewer codes cannot trigger it. It runs fixed argv only (no
shell, browser payload ignored): the running interpreter's pip with
the bundled `requirements-youtube.txt`, then `brew install ffmpeg`
only when ffmpeg is missing and brew exists. Single-flight,
30-minute subprocess timeouts, sanitized/capped live log, and
post-install verification (yt_dlp import, Whisper engine import,
ffmpeg -version). Install is blocked while a book is queued/running,
and starting/resuming/regenerating work is blocked while installing.
Setup detection invalidates import caches and checks fixed tool
locations, so Resume of the same failed YouTube job works after
install without recreating it or restarting the server.

## Telugu scanned PDF → Text PDF (2026-12-08)

`conversion_mode="telugu-text"` is a distinct plain-OCR pipeline
(`pipeline._run_telugu_text` + `telugu_text.py`), separate from the
Telugu verse-translation mode: render/preprocess/deskew/split spreads
as book mode, Tesseract `tel` (setup status checks the pack;
`ocr_setup.TeluguOcrInstaller` one-click Homebrew install, localhost
only), optional local-LLM correction (off by default on the
dedicated **Scanned PDF → Text PDF** menu — separate from New Book,
which has no conversion-mode option; OCR language selector
Telugu/Telugu+English/English/Hindi/Sanskrit drives `ocr_langs` and
script readability gates). Input/output byte sizes and
size-reduction percent are reported/logged and shown in the UI. A substantial digital Telugu layer
(≥200 Telugu letters) is used instead of OCR unless Force OCR.
Per-page raw/corrected checkpoints are fingerprint-guarded and reused
on Resume; paragraph checkpoints + segmentation.json feed Review/
Search/Chat. Primary output: searchable same-look PDF
(`telugu_text.build_searchable_pdf`): page images re-encoded JPEG
(quality presets balanced/smaller/best; near-grayscale scans stored
gray; balanced/smaller step DPI/quality down until below the
processed share of the source size) plus invisible `render_mode=3`
line strings scaled to Tesseract TSV line boxes (checkpointed per
page; older jobs re-OCR for boxes only on Resume), so extraction
copies line-by-line in reading order. Downloads/Scanned page show
ONE primary "Download searchable PDF (same look, smaller)" with
source→output sizes (size comparison is searchable-only) plus a
TXT (default on); Word/EPUB/plain-text PDF/page-images ZIP are
opt-in outputs generated only when selected (plain-text PDF is
labelled reflowed/not same look and is never a default; unselected
stale outputs are deleted on Resume and never listed). The page
has drag-drop with file info, quality cards, per-page status chips,
size cards, first-page preview and recent conversions.
Missing/failed searchable PDF shows an error + Resume button.
No translation,
pratipadartha, introduction or images; unreadable pages marked.


Scanned-book selection: the Scanned PDF page starts with an **Already scanned books** library — searchable/filterable/sortable cards with first-page thumbnails, date/pages/size/status, one-click Select/Open, Download searchable PDF, Resume and Edit text; the last selected scanned book is remembered.

## Book Studio pack 3 — analysis, separation & study aids

Pack 3 adds ten Book Studio tabs — **Confidence & repair**,
**OCR compare**, **Separation**, **Summaries & quiz**,
**Transliteration**, **Concordance**, **Duplicates**, **Readability**,
**Tables & figures** and **Audio sync** — implemented in `studio3.py`
and dispatched from `web.py` through the studio action endpoint
(`confidence`, `repair_plan`, `ocr_compare`, `separation`,
`separation_override`, `summaries`, `study_questions`,
`transliteration`, `concordance`, `duplicates`, `readability`,
`tables_figures`, `audio_manifest`, `pronunciation_glossary`).

Design rules, consistent with the rest of Book Studio:

- **Read-only over checkpoints.** Pack-3 reports are computed from the
  job's existing checkpoints/fields (raw and corrected OCR, segmented
  units, generated fields, quality flags, images/audio metadata).
  They never rewrite a checkpoint, regenerate a field, delete a
  duplicate or reclassify a block as a side effect of being viewed.
  Acting on a report uses the existing flows: Review edits, Resume /
  Process more pages, the selective quality re-run, Regenerate
  bhavam/images, and the segmentation editor — so fingerprint/resume
  semantics are unchanged.
- **One mutating action.** The separation override editor
  (`separation_override`, correcting a block's
  verse/prose/commentary/footnote/speaker class) is the only pack-3
  write; it is saved as a studio override rather than overwriting
  source checkpoints. Roles are enforced server-side: the viewer role
  is read-only across all pack-3 tabs and cannot save an override,
  the editor code can, and localhost is admin.
- **Fully local, no new dependency on a model call.** Confidence,
  OCR comparison, separation, summary levels, study questions, IAST
  transliteration/pronunciation, concordance, duplicate grouping,
  readability, table/figure reporting, the audio sync manifest and
  the pronunciation glossary are derived locally from data already in
  the job; no cloud service and no API key is involved, and viewing a
  tab does not start a heavy job.

What each piece is — and is not:

- **Field confidence / auto-repair plan:** a heuristic score per field
  from mechanical signals (completeness, placeholders, script and
  length checks, quality flags, recorded OCR confidence) and an
  ordered list of suggested repairs. It is an estimate for triage,
  not a probability of correctness: well-formed wrong meanings score
  well, and the plan neither executes nor verifies a repair.
- **OCR engine compare:** agreement/difference, script/character
  counts and confidence across the text outputs a job actually has
  (raw OCR, corrected text, digital layer, vision OCR where present).
  Agreement is not correctness, and engines without word confidence
  (vision OCR, digital text) cannot be confidence-compared.
- **Commentary/footnote/speaker separation:** pattern-based
  classification (verse numbering, speaker/footnote markers, block
  position/shape). Commentary quoting a verse, unmarked footnotes and
  unusual headings can be misclassified; the editor override exists
  precisely because the heuristic is fallible, and an override does
  not silently rewrite the underlying checkpoints.
- **Summary levels / study quiz:** condensations and questions derived
  from existing tatparyam/vivaranam/bhavam or prose fields, not a new
  authoritative translation. Errors in those fields propagate, and
  quiz items can be trivial or repetitive; they are a study aid.
- **Transliteration (IAST/pronunciation):** deterministic table-based
  IAST with an approximate pronunciation aid. Sandhi, stress,
  anusvara realisation and regional variation are not modelled, so
  pronunciation is a reading hint, not a phonetic transcription.
- **Concordance:** heuristic tokenisation with verse/paragraph
  references. Sandhi, compounds and inflections split into separate
  entries; homographs merge. Counts are occurrence counts of surface
  forms, not of lemmas or senses.
- **Duplicate verses:** exact/near-duplicate grouping by text
  similarity above a threshold. Legitimate refrains and parallel
  verses look like duplicates; grouping is a report, never an
  automatic deletion or merge.
- **Readability:** sentence/word-length and script-mixing statistics.
  There is no validated Telugu grade-level model behind it, so values
  are relative estimates for comparing passages, not reading levels.
- **Table/figure report:** heuristic detection from layout/text
  markers and image/caption checkpoints. Scanned tables can be missed
  and formatted prose mistaken for a table; detection does not imply
  the table's contents were extracted into the book.
- **Audio sync manifest / pronunciation glossary:** a mapping from
  chapters/units to narration audio with timings, plus term/IAST/
  pronunciation entries. Timings are estimates unless real narration
  timestamps were recorded; the manifest creates no audio and does
  not word-align it, and glossary pronunciations inherit the
  transliteration limits above.
