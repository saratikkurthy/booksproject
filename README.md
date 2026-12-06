# Sanskrit/Hindi Scanned PDF → Telugu Book (Fully Local)

Convert a scanned Sanskrit/Hindi book (Devanagari, image PDF) into a complete
Telugu book. Every verse is presented in this order:

**Devanagari original → Verse in Telugu lipi → Pratipadartha → Tatparyam
→ Vivaranam (context-aware, longer) → Bhavam (short essence) → honesty
note for doubtful readings; scene images at suitable places**

Outputs: **Word (.docx) + PDF** of the same book, with a **clickable Table of
Contents**, correct Telugu conjunct shaping, and **checkpoint/resume** — an
interrupted overnight run continues where it stopped instead of restarting.

Everything runs locally. No OpenAI, no Google, no cloud API, no API keys.
The LLM endpoint must be `127.0.0.1`/`localhost`; a remote URL is refused in code.

## Design in one picture

```
scanned PDF
  │  render 300 DPI (PyMuPDF) · deskew/denoise/crop · split 2-page spreads
  │  (digital PDFs: embedded text is used directly, OCR skipped)
  ▼
Tesseract OCR (san+hin) ──► raw_ocr.txt            [checkpoint per page]
  ▼
local LLM OCR correction ─► corrected.txt         [checkpoint per page]
  ▼
verse segmentation (danda । ॥, verse numbers, adhyaya/sarga headings)
  ▼
deterministic Devanagari → Telugu lipi            [checkpoint per verse]
  ▼
local LLM: pratipadartha → tatparyam → context-aware vivaranam
           (checked longer) → bhavam/note          [checkpoint per field]
  ▼
dedicated cover + miniature-style scene image about every 12 verses
  ▼
Muse-style A4 book: navy/gold cover, title page, book introduction,
chapter TOC with verse counts, clean serif verse layout
  ▼
DOCX first (Word/LibreOffice shape Telugu correctly; ReportLab does not)
  ▼
LibreOffice DOCX → PDF · clickable TOC + PDF bookmarks · TOC page numbers
filled from the first PDF outline in a second pass
```

See [DESIGN.md](DESIGN.md) for fingerprint/resume rules, failure handling,
and how each requirement is met.

## Setup on the M2 Max Mac (64 GB)

One-time downloads only: Python packages, Tesseract, LibreOffice, model files.
After that the tool works fully offline.

Guided setup script (safe to re-run; large downloads are opt-in):

```bash
bash scripts/setup_mac.sh --pull-model   # core setup + Qwen2.5-32B + --check
# bash scripts/setup_mac.sh --pull-model-14b --images
```

Or manually:

```bash
brew install tesseract tesseract-lang     # OCR engine + san/hin packs
brew install --cask libreoffice           # DOCX -> PDF with Telugu shaping
brew install ollama                       # or install Ollama.app
ollama pull qwen2.5:32b-instruct-q4_K_M   # quality (~20 GB); fits 64 GB easily
ollama pull qwen3:30b-a3b-instruct-2507-q4_K_M  # faster MoE benchmark candidate (~19 GB)
# faster alternative, roughly half the time at some quality cost:
# ollama pull qwen2.5:14b-instruct-q4_K_M
```

Static Noto Serif Telugu/Devanagari fonts are bundled and installed for
LibreOffice automatically during PDF conversion.

```bash
cd telugu-book-local
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install opencv-python-headless        # optional: deskew
pip install -r requirements-images.txt    # optional: local images (SDXL)
pip install -e .                          # gives the `telugu-book` command
```

Verify everything before a long run (fails fast with clear messages):

```bash
telugu-book --check
telugu-book --check --model qwen2.5:14b-instruct-q4_K_M
```

## Web interface + chatbot (main way to use it)

```bash
source .venv/bin/activate
telugu-book-web                 # or: telugu-book --web
# open http://127.0.0.1:8765
```

In the browser you can do everything:

1. **Select PDF** — upload a local PDF, or paste a direct PDF URL or an
   archive.org item link (e.g.
   `https://archive.org/details/gita-ananda-bhashya-tika/page/n106/mode/1up`;
   the item's PDF is resolved and downloaded, and the linked leaf becomes
   the suggested sample start page).
2. Choose pages (sample first), local model (Qwen3 / Qwen2.5), images and
   OCR correction, then **Process PDF**.
3. **All progress is live in the UI**: upload/download MB and %, stage
   timeline, overall %, per-page OCR, correction, segmentation, per-verse
   generation, images, Word/PDF build, full log, failures, report stats,
   processed-verse browser, and downloads (PDF, Word, report, texts).
   Jobs persist under `web-data/`; interrupted jobs can be resumed from
   checkpoints in the UI.
4. **Chat with the processed file**: after processing, ask questions in
   Telugu, Hindi, Sanskrit or English. The chatbot retrieves the relevant
   processed verses/pages, answers with the local model only from that
   file, and shows its sources.

The web server binds to `127.0.0.1` by default (this Mac only). The only
outbound network use is downloading a PDF URL you paste.

## Sample-first workflow (do not skip)

A local model is weaker than a cloud model at Sanskrit→Telugu
pratipadartha/tatparyam, especially on difficult verses. Judge real local
output on a few pages before committing to a full book.

```bash
# 1. OCR quality only — no LLM calls
telugu-book book.pdf --pages 1-2 --ocr-only --output-dir output-sample

# 2. Full sample book (pages 1-5): Word + PDF, images, clickable TOC
telugu-book book.pdf --sample --output-dir output-sample

#    Faster sample with the 14B model, no images:
telugu-book book.pdf --sample --model qwen2.5:14b-instruct-q4_K_M \
    --no-images --output-dir output-sample

# 3. Only after approving the sample: full book (overnight-scale for
#    ~1,000 verses at 32B; checkpointing makes it safe to interrupt)
telugu-book book.pdf --output-dir output --output-name my-book
```

Check the sample visually: Telugu conjuncts shaped (no stray virama),
per-verse order, pratipadartha/tatparyam/summary quality, images placed,
TOC links clickable and landing on the right pages.

No input PDF handy? Build a 2-verse layout sample (no OCR/LLM):

```bash
PYTHONPATH=src python3 scripts/make_sample_book.py output-sample
```

## Resume, retry, progress

- Checkpoint after **every** page OCR, page correction, verse field and image,
  written atomically under `output/.checkpoint-<name>/`.
- Re-running the same command **resumes**: completed units are reused,
  starting from the first incomplete one. `Ctrl+C` is safe at any time.
- **Fingerprint guard:** if the source PDF, page range, DPI, preprocessing,
  model or prompts change, affected checkpoints are ignored with a clear log
  message instead of silently mixing old and new results. Changing only the
  LLM model keeps good OCR and redoes correction/generation.
- Partial failures are logged, marked in the book, and skipped; the job
  continues. `--retry-failed` reprocesses only failed units (plus unfinished).
- Progress prints per page/verse (`page 12/97`, `verse 340 done`) and is
  written to `output/run.log`. A `*.report.json` records verse counts,
  unreadable verses, failures and summary-length violations honestly.

## Parallel processing

OCR correction and verse generation run with **8 parallel workers by
default** (web UI selector or CLI `--workers N`). Effective concurrency
is capped at 8 even if a larger value is requested: synthetic
short-prompt benchmarks favoured 64, but real-book prompts made Ollama
return HTTP 500 across workers at both 16 and 64. Completed checkpoints
are reused exactly as before; identical pages/segments share one task,
and logs report aggregate output tokens/sec across workers. If Ollama
returns HTTP 5xx or becomes unreachable, the stage stops, queued work is
cancelled, unfinished pages/verses are not marked failed, and Resume
continues from checkpoints after Ollama is restarted.

Ollama must be restarted with the same parallelism, otherwise it queues
the requests and there is little or no gain. On macOS with the Homebrew
service:

```bash
launchctl setenv OLLAMA_NUM_PARALLEL 8
launchctl setenv OLLAMA_MAX_LOADED_MODELS 1
brew services restart ollama
```

If Ollama was installed as the macOS app instead, set the same
`launchctl` values, quit Ollama from the menu bar, and reopen it. The
setting does not survive a reboot unless it is put in a launch agent.

Benchmark before a large book, while no job is running. Use the
realistic mode: it runs complete verse tasks (pratipadartha →
tatparyam → vivaranam → bhavam) with the real prompts and context
size. The default short-prompt mode measures decode speed only and can
badly overstate real book throughput, because real prompts are much
longer and every parallel slot carries a larger KV cache.

```bash
PYTHONPATH=src python3 scripts/benchmark_parallel.py --realistic \
  --model qwen3:30b-a3b-instruct-2507-q4_K_M \
  --workers 1,2,4,6,8 --requests-per-worker 1
```

Choose the worker count with the highest **verses/min** (and aggregate
tokens/sec), not the largest number: too many workers can reduce
throughput, exhaust memory, or make Ollama return HTTP 500. Do not raise
the pipeline cap above 8 until this realistic benchmark and a real book
run prove a higher setting stable. Parallelism does not remove any
required stage or shorten pratipadartha/tatparyam/vivaranam.

## Options

| Option | Meaning |
|---|---|
| `--pages 1-2` / `--sample` | Page range / sample-first run (pages 1–5) |
| `--output-dir`, `--output-name`, `--title` | Where and what the book is called |
| `--model NAME` | Local LLM, swappable without code changes |
| `--llm-backend ollama\|llamacpp` | Ollama (Metal) or llama.cpp server, localhost only |
| `--workers N` | Requested parallel local-LLM workers (default 8; effective cap 8; set `OLLAMA_NUM_PARALLEL=8`) |
| `--no-ocr` | Digital PDFs only |
| `--no-ocr-correction` | Skip LLM OCR-correction pass |
| `--images` / `--no-images` | Local image generation on/off |
| `--image-frequency scene\|chapter\|verse` (default scene), `--image-every N` (default 12) | Image density |
| `--image-model`, `--image-size`, `--image-style` | Local SD model/size/style phrase |
| `--summary-min-words N` | Summary floor (always also longer than tatparyam) |
| `--show-devanagari` / `--hide-devanagari` | Original Devanagari shown by default |
| `--resume` / `--no-resume` | Checkpoint reuse on/off |
| `--retry-failed` | Reprocess only failed units |
| `--check` | Setup verification |
| `--ocr-only` | OCR + save text, no LLM calls |
| `--dpi`, `--ocr-langs`, `--split-spreads`, `--no-preprocess` | Scan handling |

## Quality gates (prompt version 14)

- Verse-level OCR correction returns validated token edits only, so clean
  words cannot regress during a full-verse rewrite.
- Speaker headings are hard segmentation boundaries, even after an
  unnumbered verse.
- Pratipadartha entries carry numbered source-token indexes; missing,
  extra, reordered, tautological or grammar-label meanings are re-asked.
- Tatparyam receives same-book speaker/context and must preserve syntax;
  word-list replies are re-asked. Vivaranam that mostly copies tatparyam
  and bhavam that is not shorter than tatparyam are also re-asked.
- Introductions for a page/verse sample state that scope instead of
  presenting sample counts as whole-book totals.

## Honest limitations

- Machine-generated pratipadartha/tatparyam/summaries are a **draft** and are
  labelled as such in the book. A scholar should verify before publication.
- Verses that cannot be recovered are marked
  `[verse text not readable in source]` in place — never dropped, never
  filled from another edition.
- Speed on M2 Max with a dense 32B Q4 model is dominated by LLM output
  tokens. Prompt version 5 (Muse-style book) keeps every required stage but
  asks OCR correction for changed lines only on non-dense pages (dense pages use full-page correction), uses compact pratipadartha
  JSON pairs in small (~140-char) chunks — a chunk whose reply hits the token cap is split and redone so no tail words are dropped — avoids repeating verses in two scripts, uses one uniform 8192-token context (alternating context sizes makes Ollama reload the model), targets vivaranam at ~18% longer than tatparyam, and reuses
  identical corrected pages/segments within a run. Logs report output
  tokens and tokens/sec for correction and verse generation when Ollama
  provides timing. Actual gain depends on how many OCR lines change and
  must be judged on the sample. `--check` warns if the model may not fit
  available memory.
- Image generation needs the one-time SDXL download; if it fails for a verse,
  that image is skipped and the book continues. Cover/scene images use a
  traditional Indian miniature-style prompt, DPM++ Karras scheduler, 28 steps and
  guidance 6.5; changing the image-quality version regenerates cover/scene
  images once on resume while text checkpoints are reused.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Covers transliteration, segmentation (chapters/verses/unreadable),
fingerprint-guarded checkpoint/resume, summary-longer-than-tatparyam
regeneration, page ranges, and DOCX TOC field/bookmarks/hyperlinks/layout order.

Existing jobs can be extended from the web UI with **Process more pages**: enter another range such as `35-39` (or blank for the full book). The combined selection is processed in the same job, reusing checkpoints for already-processed pages/verses and rebuilding Word/PDF/chat for the combined book. The **Model for new/unfinished pages** dropdown beside it can switch model (for example to the faster MoE) for the new pages only: completed correction/verse checkpoints from the previous model are kept, not redone. The model dropdown in “Select PDF” applies to new jobs only. Both model dropdowns list only models installed in local Ollama (no hardcoded list, so newly pulled models appear without a code change); the new-job dropdown remembers your last choice and otherwise defaults to `qwen3:32b-q4_K_M` when installed, rather than whichever model was pulled most recently.


Prompt version 15 adds optional local Sanskrit parser grounding: install `sanskrit-parser` (in requirements.txt) and long-token sandhi/compound split hints are supplied to pratipadartha, tatparyam and quality review as advisory hints. If unavailable, generation continues without hints.


Human review workflow: in the web UI, open a processed verse, edit Devanagari/Telugu/pratipadartha/tatparyam/vivaranam/bhavam/note, tick Reviewed, Save review, then Resume to rebuild Word/PDF. Edits are stored in `output/review-overrides.json` and applied over draft checkpoints without overwriting them.

Auto-flag + selective re-run: after generation every verse is checked for mechanical quality flags (missing/placeholder fields, pratipadartha tautology/grammar label/mixed script, word-list or transliteration-copy tatparyam, copied/too-short vivaranam, too-long bhavam, damaged source). Flagged verses are listed in `output/quality-flags.json` and shown with ⚠ in Human review. With `--quality-model <denser-model>` (or the web “Quality model” dropdown), only flagged verses are regenerated once with that model and the version with fewer flags is kept; unflagged verses are not regenerated, source-damage flags are not re-run, and Resume does not repeat an attempted re-run. Example for a large book: fast MoE draft + dense quality model, e.g. `--model qwen3:30b-a3b-instruct-2507-q4_K_M --quality-model qwen3:32b-q4_K_M`. Flags cannot prove a meaning correct; remaining flagged verses are the human-review queue.
