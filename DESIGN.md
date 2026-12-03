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
| `llm.py` | Ollama `/api/chat` and llama.cpp `/v1/chat/completions`, stdlib only, retries, JSON extraction, model-memory estimate + fit warning |
| `prompts.py` | Separate versioned prompts: OCR correction, pratipadartha (JSON), tatparyam, summary (simple + longer), image scene, caption |
| `generation.py` | Per-field generation with validation and re-ask: pratipadartha JSON schema + Telugu check; tatparyam Telugu check; summary word-count > tatparyam or regenerate/extend |
| `images.py` | diffusers SD/SDXL, MPS on Apple Silicon, consistent style phrase, atomic save, failure-isolated |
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
6. **Local images:** diffusers SDXL, LLM scene prompt, consistent style,
   cached, configurable, skip-on-failure. ✔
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
