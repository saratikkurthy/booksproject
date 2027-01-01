# Sanskrit / Hindi / English PDF → Telugu Book (Fully Local)

Convert a scanned or digital Sanskrit, Hindi or English book into a
complete Telugu book, fully locally.

- **Sanskrit** (default in the Web UI): verse mode. Every verse is
  presented in this order:

**Devanagari original → Verse in Telugu lipi → Pratipadartha → Tatparyam
→ Vivaranam (context-aware, longer) → Bhavam (detailed description, aim 80–150 words) → honesty
note for doubtful readings; scene images at suitable places**

- **Hindi** and **English**: prose mode. Chapters and paragraphs are
  segmented and translated paragraph by paragraph into faithful Telugu
  prose. No pratipadartha/tatparyam/vivaranam fields are produced; the
  book body shows the Telugu translation only, while the original
  paragraph is kept in checkpoints, the report inputs, human review and
  chat sources. Chapter headings are translated.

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
Tesseract OCR (san+hin / hin / eng) ──► raw_ocr.txt [checkpoint per page]
  ▼
local LLM OCR correction ─► corrected.txt         [checkpoint per page]
  ▼
segmentation (Sanskrit verses, or Hindi/English chapters + paragraphs)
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

## Setup: Mac or Windows (same zip)

- **Windows**: step-by-step in [WINDOWS.md](WINDOWS.md) — one command `.\run.bat` (or double-click `run.bat`; do not run `.\run.ps1` directly, Windows blocks it).
- **OCR-only (Ollama optional)**: Windows `.\run.bat -OcrOnly`, Mac `./run.sh --ocr-only` — skips Ollama install + model downloads; Text PDF only (Tesseract/Surya) works, translation/chat need Ollama later. See WINDOWS.md / MAC.md.
- **Mac**: step-by-step in [MAC.md](MAC.md) — double-click `Start Telugu Book.command` after one-time setup below.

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
brew install tesseract tesseract-lang     # OCR engine + san/hin/eng packs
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
pip install -r requirements-images.txt    # optional: local image presets
pip install -e .                          # gives the `telugu-book` command
```

After one-time setup, verify everything in the Web UI **Setup status**
panel (below) before a long run.

## Web interface + chatbot (the way to use it)

**Everything is done from the Web UI.** No command prompt is needed for
processing a book: every processing option is in the browser, with basic
options visible and the rest under **Advanced options**. The command line
remains only as a developer alternative (see the end of this README).

The Dashboard has one primary **Start a New Book** action, plain-language
status and “what next” guidance for the current book, and a setup-health
summary. **New Book** is a guided 3-step flow (1 Choose source — PDF file /
PDF link / YouTube URL / Webpage cards, 2 Language & pages/minutes, 3 Model, images & start)
with a summary and inline validation before starting; all options remain
available, with the rest under **Advanced options**. **My Books** cards show
status, progress, counts and one primary next action (Download PDF / View
progress / Resume) with secondary actions under **More…**. **Progress**
shows a plain status header above the detailed log, with auto-scroll toggle
and highlighted errors. On phones a bottom menu (Home / New / Jobs / Log /
Chat) is shown.

Double-click **Start Telugu Book.command** in the project folder. It
starts the local web server and opens <http://127.0.0.1:8765> in the
browser. Leave that server window open while using the page; no typing
in Terminal is needed.

### Monitor from other devices (same Wi-Fi)

The Web UI is reachable from a phone, tablet or another computer on the
**same Wi-Fi**, so jobs can be monitored and controlled without logging
into the Mac. On the Mac, open **Settings & Access → Access from other
devices**. Under **Same Wi-Fi** it shows an address such as
`http://Sarats-MacBook-Pro.local:8765` or `http://192.168.1.20:8765`,
plus the **access code**. Open that address on the other device and enter
the code once; it is remembered in a cookie. On the Mac itself no code is
needed. If macOS asks whether to allow incoming connections, click
**Allow**.

### Family access over the internet (private Tailscale)

Family in other locations can use the tool while it runs on Sarat's Mac,
through a **private Tailscale network** plus the app access code. This is
not public internet exposure: do **not** port-forward the router, use
Tailscale Funnel, ngrok, or any public tunnel.

**Sarat, on the Mac (no command prompt):**

1. Install the **Tailscale** app on the Mac and sign in.
2. Ask each family member to install Tailscale on their phone/tablet/
   computer and sign in with their own account.
3. In the Tailscale admin console, either invite the family users to the
   tailnet or, preferably, share **only this Mac** with each family
   member (Machines → this Mac → Share). Family accept the invite/share
   and make sure Tailscale shows **Connected**.
4. Keep the Mac plugged in and awake (System Settings → Battery/Energy:
   prevent automatic sleeping while plugged in), leave
   **Start Telugu Book** running, and click **Allow** if macOS asks about
   incoming connections.
5. Open the Web UI on the Mac → **Settings & Access → Access from other
   devices → Family over internet (Tailscale)**. Send family the
   `http://100.x.x.x:8765` address shown there and the access code
   privately. If no Tailscale address is shown, check Tailscale is
   connected on the Mac and reopen the page.

**Family, on their device:**

1. Open Tailscale and confirm it is **Connected** and the invite/share
   from Sarat has been accepted.
2. Open the `http://100.x.x.x:8765` address Sarat sent.
3. Enter the access code once; it is remembered in a cookie. Repeated
   wrong codes temporarily lock that device out for a few minutes.

**Important limits and safety:**

- The Mac must stay awake with the server running; if it sleeps, is shut
  down, or loses internet, family cannot reach the page.
- Only **one heavy job runs at a time** on the Mac, whoever starts it.
- Anyone with the access code has **full job control**: start, resume and
  delete jobs, edit reviews, chat, and download outputs. Share it only
  with trusted family.
- Inviting users to the tailnet, and even sharing this Mac, can let
  family reach other services on the Mac unless Tailscale access controls
  restrict them to this Mac on **TCP 8765**. Prefer sharing only this Mac,
  and add that restriction in Tailscale access controls if available on
  your plan.
- New/regenerated access codes are 12 characters (`XXXX-XXXX-XXXX`); an
  older saved code keeps working until regenerated. **Regenerate access
  code** in Settings & Access invalidates the old code and all cookies.
- To revoke access: remove the family user or unshare this Mac in the
  Tailscale admin console, then regenerate the access code on the Mac.

In the browser:

1. **Select source** — **PDF file** (upload), **PDF URL** (direct PDF
   link or archive.org item link; the item's PDF is resolved and
   downloaded), or **Website URL** (a public article page: headings
   become chapters, paragraphs become Telugu paragraphs; loose
   div/section/article/span text split by line breaks and
   double-danda/numbered endings is captured, so Telugu-script
   scripture pages without paragraph tags work; navigation, scripts
   and footers are stripped).
2. Enter title/subtitle/source note if wanted, choose **Source language**
   (Sanskrit / Telugu / Hindi / English; **Auto** for a website —
   Telugu-script page becomes Telugu verse mode, Devanagari page
   becomes Hindi prose, otherwise English; Sanskrit gives Devanagari
   verse mode, Telugu gives Telugu-script Sanskrit verse mode with
   pratipadartha/tatparyam/vivaranam/bhavam and the original Telugu
   verse shown once),
   **Pages** (PDF only), **Maximum verses/paragraphs**,
   **Sample mode**, **Local model**, optional **Quality model**,
   **Parallel workers**, images and OCR correction.
3. Open **Advanced options** only if needed: output file name, book
   introduction, correction/review/vision models, generation mode
   (single call per verse by default), quality review (flagged only
   by default; full review optional),
   thinking, OCR on/off, Force OCR, OCR languages, preprocessing, split
   spreads, DPI, OCR-only, summary minimum words, show/hide Devanagari,
   fonts, image frequency/every/model/size/style, local LLM
   backend/URL/timeout/retries, and retry-failed. Model dropdowns list
   models installed in Ollama; correction/review can be “Same as main
   model”, vision can be “None (use Tesseract OCR)”, and quality can be
   “None (flag only, no re-run)”.
4. Click **Process**. **All progress is live in the UI**:
   upload/download, stage timeline, overall %, per-page OCR, correction,
   segmentation, per-verse/paragraph generation, images, Word/PDF build,
   full log, failures, report stats, processed verse/paragraph browser,
   human review, and downloads (PDF, Word, report, quality flags, texts).
5. **Setup status** in the UI checks Tesseract, OCR languages for the
   selected source language, LibreOffice, the selected local LLM
   backend/model, installed Ollama models, and image packages for the
   selected image preset. Click **Recheck** after changing
   model/backend/URL/language/image settings.
6. To continue a job, select it under **Books / jobs**, adjust any
   settings in the Resume/Process-more area (including its Advanced
   options), then click **Resume** or **Process more pages**. Settings are
   stored with the job. Source language and output file name are chosen
   at creation and shown read-only afterwards so checkpoints, chat and
   downloads are not orphaned. **Fresh restart** (in Resume Advanced
   options) archives old checkpoints and redoes everything once.
7. **Chat with the processed file**: after processing, ask questions in
   Telugu, Hindi, Sanskrit or English. Answers use only that file and
   show sources.

The only outbound network use is downloading a PDF/website URL you
paste. Website fetching refuses private/local addresses (including
redirect targets), embedded credentials and pages over 5 MB; the page
is fetched once and the extraction is checkpointed, so Resume does not
fetch it again — except a checkpoint with 0 readable blocks, which is
invalidated and refetched on Resume. Sites answering HTTP 202 with an HTML body are accepted;
an empty/bot-check 202 is retried once, then reported clearly (no
CAPTCHA bypass). Pages that need JavaScript or login may extract little
or no text. For a website, **Sample mode** means the first 12
paragraphs and Pages is ignored; to process more of the page later,
Resume the same job with a larger Maximum paragraphs. Separator blocks
(`***`, `---`), standalone numbers and punctuation-only fragments between
paragraphs are not paragraphs and never become failed translations; short
real dialogue ("Yes.", "Om") is kept and one-word Telugu is accepted.
Resuming a job created before this fix repairs it: successful
translations, images and the introduction are reused, and the failed
tiny blocks disappear from the rebuilt book.

### Exact Web UI samples

- **Website sample:** New Book → **Website URL** tab → paste the article
  URL → Source language **Auto** (a Telugu-script page is detected as
  Telugu verse mode) → tick **Sample mode** (first 12
  paragraphs/verses) → Local model `gemma4:31b` → Parallel workers `4` →
  **Process**. Approve the sample, then Resume the same job with
  Maximum verses/paragraphs blank for the whole page.
- **English sample:** Select PDF → choose the English PDF → Source
  language **English** → Pages `1-5` (or tick **Sample mode**) → Local
  model `gemma4:31b` → Parallel workers `4` → Advanced options → Output
  file name `english-telugu-sample` → **Process**. Approve the sample
  translation, chapter headings, TOC and images before a full book.
- **Hindi sample:** Select PDF → choose the Hindi PDF → Source language
  **Hindi** → Pages `1-5` (or tick **Sample mode**) → Local model
  `gemma4:31b` → Parallel workers `4` → Advanced options → Output file
  name `hindi-telugu-sample` → **Process**.
- **Sanskrit chapter sample:** Select PDF → choose the Sanskrit PDF →
  Source language **Sanskrit** → Pages `1-4` → Maximum verses/paragraphs
  `28` → Local model `gemma4:31b` → Parallel workers `4` → Advanced
  options → Correction model `qwen3:32b-q4_K_M`, tick **Force OCR** if the
  digital text layer damages Devanagari, Output file name
  `varuna-chapter1` → **Process**.

## Sample-first workflow (do not skip)

A local model is weaker than a cloud model at Sanskrit→Telugu
pratipadartha/tatparyam, especially on difficult verses. Judge real local
output on a few pages before committing to a full book. In the Web UI,
tick **Sample mode**, leave Pages blank and click **Pre-check** (Pages auto-fills with a 5-page body sample such as 5-9, skipping front matter — verify before Process), or set explicit Pages and
Maximum verses/paragraphs, process, inspect the PDF/Word, log, verses and
images in the UI, and only then process more pages or the full book in
the same job. For OCR quality only, tick **OCR only** in Advanced options.

Check the sample visually: Telugu conjuncts shaped (no stray virama),
per-verse order, pratipadartha/tatparyam/summary quality, images placed,
TOC links clickable and landing on the right pages.

## Resume, retry, progress (Web UI)

- Checkpoint after **every** page OCR, page correction, verse field /
  paragraph translation and image, written atomically in the job folder.
- Select the job and click **Resume**: completed units are reused,
  starting from the first incomplete one. **Process more pages** extends
  the same job to a larger page selection and rebuilds Word/PDF/chat.
- **Fingerprint guard:** if the source PDF, page range, DPI, preprocessing,
  model or prompts change, affected checkpoints are ignored with a clear
  log message instead of silently mixing old and new results. Changing
  only the LLM model keeps good OCR and redoes correction/generation;
  completed checkpoints from a previous main model are kept when switching
  models for new/unfinished work in the UI.
- Partial failures are logged, marked in the book, and skipped; the job
  continues. **Retry failed** (Advanced options, on by default)
  reprocesses only failed units plus unfinished work. **Fresh restart**
  archives old checkpoints and redoes everything once.
- Progress, failures, report stats and downloads are shown in the UI.
  The run report records verse/paragraph counts, unreadable units,
  failures and summary-length violations honestly.
- **Translation tokens per book + Telemetry page (build
  2026-12-17.4):** every book card in My Books and the selected book's
  Progress show **Translation tokens** — the actual prompt+output
  tokens reported by the local Ollama/llama.cpp server for correction,
  generation, review, quality re-run, introduction, image prompts and
  regeneration, updating live during a run, with prompt/output/calls
  and by-model/by-stage breakdown in Progress. Counts are stored in a
  local SQLite telemetry DB, **`web-data/telemetry.db`** (survives zip
  updates preserving `web-data`; design in `docs/TELEMETRY_DB.md`):
  one append-only row per usage-bearing LLM call with book, run,
  category, stage, model, backend, unit (page/verse/paragraph),
  timing and status — never prompt/response text.
  **Telemetry** is its own separate side-menu page (not part of
  Progress): compact library summary, then one visual section/card per
  book with cover, big translation-token total, prompt/output bar,
  calls, average/call, output speed, last used, history label,
  by-stage mini bars, model chips, daily sparkline and separate chat
  tokens. Book sections can be searched and sorted by tokens/recent/
  name, and expanded for runs/recent calls. Filters/export and the
  library charts/tables are collapsed below the book sections. The
  **View telemetry** link on a My Books card or
  Progress opens the viewer filtered to that book, and
  **Settings → Token telemetry** links to it too. Auto-refresh can
  update it every 10 seconds while a job runs. View-only family access
  can see the read-only aggregates; filtered CSV/JSON export is
  editor/admin only.
  The per-book `token_usage.json` remains as fallback/cache and is
  imported into the DB exactly once; Stop/Resume/restarts keep adding
  to the same total and reused checkpoints add nothing. Chat tokens
  are counted separately and never inflate the translation total.
  Books processed before token tracking show **Not recorded** (old
  logs never recorded prompt tokens, so no honest backfill is
  possible); if tracking starts mid-book the total is labelled "since
  tracking started". A corrupt telemetry DB is quarantined by rename
  and recreated with totals re-imported from JSON; checkpoints are
  never touched.

## Images: quality presets, Hindu authenticity, regenerate

New jobs default to **High quality (recommended) — Z-Image-Turbo**.
Existing jobs keep their stored image model until you change it in
Resume settings or in **Downloads → Regenerate images**. An untouched
old default style is upgraded to the Hindu-authentic style; a style you
edited is kept.

| Web UI preset | Model | First download | Settings | Notes |
|---|---|---:|---|---|
| High quality (recommended) | `Tongyi-MAI/Z-Image-Turbo` | ~33 GB | 9 steps, guidance 0, bf16 | Apache-2.0; best default quality/speed balance to sample first |
| Fast quality | `black-forest-labs/FLUX.2-klein-4B` | ~24 GB | 4 steps, guidance 1, bf16 | Apache-2.0; faster, sample quality |
| Best detail, very slow | `Qwen/Qwen-Image-2512` | ~58 GB | 50 steps, true_cfg_scale 4, bf16 | Apache-2.0; very slow on Mac/MPS |
| Balanced/current | `stabilityai/stable-diffusion-xl-base-1.0` | smaller | 40 steps, guidance 6, DPM++ Karras | Existing SDXL choice |
| Custom model ID | your model id | depends | routed by model id / generic diffusers pipeline | Advanced option in the same dropdown |

First use downloads the selected model once; after that image
generation is local/offline. Keep the Mac awake and plugged in during
the download and generation. **Sample first:** process a small sample
or regenerate one cover/scene image, judge Hindu authenticity, faces,
hands, clothing, architecture and speed, and only then regenerate a
full book's images.

For Sanskrit/Telugu scripture the default style and scene/cover prompts
specify an authentic Hindu devotional Pahari/Rajput miniature: ancient
India, correct named-deity iconography/attributes/vahana/weapons/
clothing without inventing attributes, rishis/devotees in dhoti,
angavastram or saree with tilak/sacred thread/rudraksha where
appropriate, and Hindu temple shikhara/gopuram, diya, lotus, conch and
kamandalu only when scene-appropriate. Other-religion architecture,
clothing, symbols or figures are excluded unless the source scene
explicitly requires them. For Hindi/English prose that is not Hindu
scripture, the prompt preserves the source's own tradition/setting
instead of forcing Hindu elements.

### Regenerate bhavam for an already processed book (Web UI only)

Bhavam is the detailed description (aim 80–150 words / 4–7 sentences,
at least as long as vivaranam), not a short essence. New and unfinished
verses get detailed bhavam automatically. Existing completed verses
keep their old bhavam on ordinary Resume — upgrading does not force
full text regeneration — until you explicitly regenerate it:

1. Select the processed job in **Books / Jobs**, then click
   **Regenerate bhavam** (or open **Downloads** directly).
2. In **Regenerate bhavam for this processed book**, choose the model
   and parallel workers, then click **Regenerate all bhavam**. For one
   verse, use **Review → Regenerate this bhavam**.
3. Watch **Live Log** (`Regenerate bhavam x/y`). Only bhavam is
   regenerated; OCR, correction, segmentation, pratipadartha,
   tatparyam, vivaranam and image checkpoints are reused, and
   Word/PDF are rebuilt.
4. **Stop bhavam regeneration** keeps completed verses and the previous
   book; clicking **Regenerate bhavam** again resumes the remaining
   verses. If generation fails for a verse, its previous bhavam is
   kept; if nothing succeeds, the previous book is unchanged.

Speed: detailed bhavam is longer output per verse than the old short
bhavam, so generation and Regenerate-all take longer (one detailed
local-LLM call per verse, parallel across workers).

### Regenerate images for an already processed book (Web UI only)

1. Open **Books / Jobs**, select the processed book, then click
   **Regenerate images** (or open **Downloads** directly).
2. In **Regenerate images for this processed book**, choose the image
   preset/model, style, frequency/every and size.
3. Click **Regenerate all images**, **Regenerate cover only**, or
   **Regenerate this image** beside one existing scene image (also
   available for a verse/paragraph in **Review**).
4. Watch **Live Log** for the selected model, steps/guidance and
   `Regenerate images x/y` progress.

This reuses OCR, correction, segmentation and verse/paragraph text
checkpoints — **no text is regenerated** — regenerates scene prompts
and images even if fingerprints match, and rebuilds Word/PDF. Changing
the image model/style/frequency on Resume likewise regenerates images
only while text checkpoints are reused. A new image replaces the old
image only after it succeeds; if generation fails, the previous image
is kept, a backend/model-load failure stops further attempts, and the
Live Log/report say what was skipped. **Stop image regeneration**
stops between images, keeps completed images and the previous book,
and clicking **Regenerate images** again with the same settings
resumes only the remaining images.

If the installed diffusers is too old for a preset, Setup status / Live
Log show an error such as: `Local image packages are too old for
Tongyi-MAI/Z-Image-Turbo: diffusers does not provide ZImagePipeline.
Update the image packages through the existing setup flow, then Resume
or Regenerate images; the existing book/images are kept and no text is
regenerated.` Update the image packages through the existing setup
flow, reopen the Web UI, check **Settings & Access → Setup status**,
then Resume or Regenerate images.


## Parallel processing

OCR correction and generation run with **8 parallel workers by default**
(Web UI **Parallel workers** selector). Effective concurrency is capped
at 8 even if a larger value is requested: synthetic short-prompt
benchmarks favoured 64, but real-book prompts made Ollama return HTTP 500
across workers at both 16 and 64. Completed checkpoints are reused;
identical pages/segments share one task, and logs report aggregate output
tokens/sec. If Ollama returns HTTP 5xx or becomes unreachable, the stage
stops, unfinished work is not marked failed, and Resume continues from
checkpoints after Ollama is restarted.

Ollama itself must allow matching parallelism, otherwise requests queue
there. That is a one-time Ollama server setting outside the book Web UI
(`OLLAMA_NUM_PARALLEL`, and `OLLAMA_MAX_LOADED_MODELS=2` when using
separate correction/review models); it does not survive a reboot unless
put in a launch agent. Parallelism does not remove any required stage or
shorten pratipadartha/tatparyam/vivaranam.

## Web UI options

Basic options are always visible; everything else is under **Advanced
options** for both new jobs and Resume/Process-more-pages. All settings
are stored with the job and validated on the server.

| Web UI control | Meaning |
|---|---|
| Local file / URL, title, subtitle, source note | Source PDF and title-page details |
| Source language | Sanskrit/Telugu verse mode, or Hindi/English paragraph translation |
| Pages, Sample mode, Maximum verses/paragraphs | Page selection and sample limits |
| Local model, Quality model, Parallel workers | Main generation, auto-flag re-run model, concurrency |
| Images, OCR correction | Cover/scene images and LLM OCR correction on/off |
| Output file name, Introduction | Download file base name; optional custom introduction |
| Correction / Review / Vision models | Separate correction, cross-check, or vision-OCR models |
| Generation mode, Quality review | Single call per verse (default) or per-field calls; review flagged only (default), full review, or none |
| Model thinking | Slower reasoning mode |
| OCR, Force OCR, OCR languages, preprocessing, split spreads, DPI, OCR only | Scan/digital-text handling |
| Summary minimum words, Show Devanagari, fonts | Book content and typography |
| Image frequency/every/model/size/style | Local image generation |
| LLM backend/URL/timeout/retries | Local Ollama or llama.cpp server settings |
| Retry failed, Fresh restart | Resume behaviour |

Source language and output file name are set at job creation and shown
read-only afterwards. The job's output folder is managed by the Web UI;
use the download links in the UI for PDF/Word/report/text files.

## Quality gates (prompt version 14)

- Verse-level OCR correction returns validated token edits only, so clean
  words cannot regress during a full-verse rewrite.
- Speaker headings are hard segmentation boundaries, even after an
  unnumbered verse.
- Pratipadartha entries carry numbered source-token indexes; missing,
  extra, reordered, tautological or grammar-label meanings are re-asked.
- Tatparyam receives same-book speaker/context and must preserve syntax;
  word-list replies are re-asked. Vivaranam that mostly copies tatparyam
  and bhavam below the detailed floor (at least 40 words, 1.8× tatparyam, and at least as long as vivaranam) are also re-asked with the required minimum named.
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
  prefilters OCR lines deterministically and sends only suspicious lines (broken conjuncts, isolated matras, garbage/mixed-script glyphs, repeats, fragments, page-number candidates) for compact token edits only ([line, original, corrected], capped at 120 output tokens / 10 edits, temperature 0, JSON-schema structured output; clean pages make no LLM call, at most one call per page, truncated/invalid replies salvage and are accepted with no retry, never a full-page rewrite), uses compact pratipadartha
  JSON pairs in small (~140-char) chunks — a chunk whose reply hits the token cap is split and redone so no tail words are dropped — avoids repeating verses in two scripts, uses one uniform 8192-token context (alternating context sizes makes Ollama reload the model), targets vivaranam at ~18% longer than tatparyam, and reuses
  identical corrected pages/segments within a run. Logs report output
  tokens and tokens/sec for correction and verse generation when Ollama
  provides timing, plus the compact-edit count per page. Actual gain depends on how many OCR tokens change and
  must be judged on the sample. Setup status in the Web UI shows whether the selected local
  model/backend is reachable.
- Image generation needs a one-time download for the selected preset
  (see the image table above); if it fails for a scene, the previous
  image is kept where one exists and the book continues. Changing the
  image-quality version regenerates cover/scene prompts/images once on
  Resume while text checkpoints are reused. Image quality and Hindu
  authenticity must be judged on a one-cover/scene sample on the Mac;
  local image models can still produce wrong iconography, faces or
  hands.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Covers transliteration, segmentation (Sanskrit chapters/verses/unreadable
and Hindi/English chapters/paragraphs), prose translation pipeline,
fingerprint-guarded checkpoint/resume, summary-longer-than-tatparyam
regeneration, page ranges, and DOCX TOC field/bookmarks/hyperlinks/layout order.

Existing jobs can be extended from the Web UI with **Process more
pages**: enter another range such as `35-39` (or blank for the full
book). The combined selection is processed in the same job, reusing
checkpoints and rebuilding Word/PDF/chat. All model dropdowns list only
models installed in local Ollama (no hardcoded list, so newly pulled
models appear without a code change); the new-job main-model dropdown
remembers your last choice and otherwise defaults to
`qwen3:32b-q4_K_M` when installed.


Prompt version 15 adds optional local Sanskrit parser grounding: install `sanskrit-parser` (in requirements.txt) and long-token sandhi/compound split hints are supplied to pratipadartha, tatparyam and quality review as advisory hints. If unavailable, generation continues without hints. Prompt version 16 adds a small bundled offline Sanskrit glossary (common function words, pronouns, particles and frequent verb/noun forms with Telugu glosses) supplied as advisory hints to the same prompts, so negation, pronoun person/case and verb forms are grounded without any cloud dictionary. Printed verse numbers, when present and sequential, now govern segmentation: unnumbered half-verse fragments (including a speaker heading falling mid-verse) merge into the following numbered verse instead of inflating the verse count, and invocation/colophon lines are never counted as verses.


Speed (prompt version 17): Sanskrit verse generation defaults to **single-call mode** — one LLM call returns pratipadartha, tatparyam, vivaranam, bhavam and note as JSON, with the verse/context/hints sent once instead of repeated across five calls. The reply must pass the same validation gates (complete token coverage, long-compound splits, no tautology/grammar labels, connected-prose tatparyam, vivaranam longer than tatparyam, detailed bhavam at least as long as vivaranam); after one retry an invalid reply falls back to the older per-field generation. **Quality review defaults to flagged only**: the draft-review-revise call runs only when mechanical quality flags fire; choose Full review in Advanced options to review every verse (slower), or No review. Completed prompt-16 correction/generation checkpoints are kept on Resume, so upgrading mid-book only speeds up unfinished verses.

Human review workflow: in the web UI, open a processed verse/paragraph, edit its fields (Devanagari/Telugu/pratipadartha/tatparyam/vivaranam/bhavam/note for Sanskrit; original paragraph/Telugu translation/note for Hindi/English), tick Reviewed, Save review, then Resume to rebuild Word/PDF. Edits are stored in `output/review-overrides.json` and applied over draft checkpoints without overwriting them.

Auto-flag + selective re-run: after generation every verse is checked for mechanical quality flags (missing/placeholder fields, pratipadartha tautology/grammar label/mixed script, word-list or transliteration-copy tatparyam, copied/too-short vivaranam, bhavam too short, damaged source). Flagged verses are listed in `output/quality-flags.json` and shown with ⚠ in Human review. With a **Quality model** chosen in the Web UI, only flagged verses are regenerated once with that model and the version with fewer flags is kept; unflagged verses are not regenerated, source-damage flags are not re-run, and Resume does not repeat an attempted re-run. Example for a large book: fast MoE main model + dense quality model in the two dropdowns. Flags cannot prove a meaning correct; remaining flagged verses are the human-review queue. A **bhavam too short** flag never triggers whole-verse re-run; use Regenerate bhavam below.

## Developer alternative: command line

The CLI (`telugu-book`) remains for developers and automated tests only;
it is not needed to use the tool. Every user-facing CLI processing option
has a Web UI equivalent above. Server launch settings (host/port/data
folder) and the CLI output folder are the only non-UI items: in the Web
UI the job folder and downloads are managed for you, and Setup status
replaces the CLI setup check.

## Enhancements (2026-12-08)

All six are in the Web UI; processing stays fully local.

1. **Multi-chapter website books** — New Book → Webpage → tick
   *Multi-chapter website book* (set Maximum website chapters). Same-site
   chapter links (index/sidebar/next-chapter) are crawled in order into one
   job with dedupe, same-host/path guards, SSRF checks on every page,
   robots.txt respect and a politeness delay. Per-chapter checkpoints are
   saved in `website.json`; Resume refetches only missing/failed chapters.
   Single-page mode remains when unticked.
2. **EPUB + audio narration** — Downloads → *Make EPUB* (cover, TOC,
   chapters, images, glossary appendix, Telugu fonts) and *Generate audio*
   (chapter-wise Telugu narration, local only: macOS Telugu voice via
   `say` if installed, else Piper with a local Telugu model; if neither,
   the UI shows setup guidance — never cloud). Audio chapters are
   checkpointed, playable/downloadable in the UI, stoppable/resumable.
3. **Search, glossary & notes** — Review → *Search whole book* (all fields
   + family notes), *Glossary* (auto-built from pratipadartha, also an
   appendix in PDF/Word/EPUB when enabled in New Book), per-verse notes/
   comments with your name and bookmarks.
4. **Book queue** — Dashboard → Book queue. Books run one at a time in
   order; reorder (↑/↓) or remove queued books. The queue survives
   restarting the server; queued books resume automatically.
5. **Pre-check preview** — New Book → *Pre-check before starting* for a PDF
   file or webpage: pages/chapters, estimated verses/paragraphs, text-layer
   /OCR warnings, estimated time range, sample recommendation. No
   generation happens in pre-check.
6. **Family roles** — Settings & Access (on the Mac): editor code = full
   control (the existing code keeps working); *Generate view-only code* =
   browse/download/search/chat only, cannot start/stop/delete/regenerate/
   edit. Localhost is always admin. Regenerating a code invalidates old
   logins for that role.


## YouTube video → Telugu book (Web UI only)

**New Book → YouTube URL.** Paste a watch / youtu.be / shorts / live /
embed video link, or a playlist link (one chapter per video, capped by
Advanced → YouTube → Maximum playlist videos, default 20). A watch link
that also contains a playlist id is treated as the single video.

Default flow is **from the audio**, as requested: yt-dlp fetches only
the pasted URL's audio, a local Whisper engine transcribes it on this
Mac (mlx-whisper on Apple Silicon if installed, else faster-whisper,
else openai-whisper), transcript segments keep timestamps and merge
into paragraphs, chapters come from YouTube chapters when present
otherwise time sections (default every 10 minutes), and paragraphs are
translated into Telugu with the chosen local model. English/Hindi/
Sanskrit speech is translated; Telugu speech (selected, dominant
Telugu script, or a Telugu title/metadata hint) stays Telugu with
deterministic punctuation/spacing cleanup only — it is never sent to
the LLM for rewriting. Other languages are translated in
sentence-boundary chunks with a length-ratio check, so absurdly
short/long or repetition-loop output is retried, chunk-split, or
accepted only as flagged best-effort. Whisper runs with
anti-hallucination settings (no previous-text conditioning,
no-speech/logprob/compression thresholds where supported) and
repetition-loop segments are trimmed/dropped. Page-chrome titles
(e.g. 'Skip navigation … Avatar image …') are cleaned to the
metadata title. Language is re-evaluated on every Resume from the
title/metadata hint plus transcript script: an explicit title mention
('In Telugu …') beats a stored metadata/detected code such as `ta`,
and Tamil-script transcript chunks for a Telugu-hinted video are
re-transcribed with the Telugu hint instead of being translated as
Tamil gibberish. The app build is shown in **Settings & Access** and
the page footer, and printed first in Live Log at every job start
(`Telugu Book build: …`); if that line is missing or older, the new
zip is not installed or the old server is still running. Resume repairs failed/implausible/Telugu-rewritten
paragraphs and re-transcribes only repetition/language-bad chunks,
reusing audio, good transcript chunks, images and (for non-YouTube
prose) the introduction; the introduction is regenerated when a
YouTube title/language/paragraph repair changes it. Title/channel/date/duration/source
URL go into the source note and report; downloads include the
timestamped transcript and YouTube metadata JSON. PDF, Word, EPUB,
cover/scene images, chat, search, notes, queue, pre-check and family
roles work as for other books. Glossary is pratipadartha-based, so it
is normally empty for YouTube prose.

Exact Web UI steps:

1. **Settings & Access → Setup status → Install YouTube tools**
   (on the Mac/localhost only; family editor/viewer access cannot
   install tools). One click installs `requirements-youtube.txt`
   (yt-dlp + local Whisper) into the running app's `.venv` and
   ffmpeg through Homebrew when available, with progress and a live
   install log in the page. First install downloads packages and can
   take several minutes; keep the Mac awake and do not start/resume
   a book until it finishes. If a YouTube job already failed because
   yt-dlp was missing, do not recreate it — after setup succeeds, go
   to **My Books**, select that job, and click **Resume**. If
   Homebrew itself is missing, the page says so; install Homebrew
   once from https://brew.sh (macOS may ask for your password),
   relaunch **Start Telugu Book.command**, and click the button
   again. No command-prompt setup is needed.
2. **New Book → YouTube URL**: paste the link. Choose the
   **Transcription model** (sizes shown; default **Large v3**
   ~3.1 GB first download — recommended for Telugu/Indic speech,
   singing and music; Large v3 Turbo ~1.6 GB is faster for clear
   speech; Tiny ~75 MB, Base ~145 MB, Small ~465 MB, Medium
   ~1.5 GB). First use downloads it once, then transcription is
   local/offline. When the title or Source language names a
   language (e.g. "In Telugu"), Whisper is forced to that language
   with a title/channel initial prompt and temperature 0 / beam
   search instead of auto-detect. On Resume, a transcript chunk
   that looks garbled (replacement characters, Cyrillic/mixed
   scripts, repetition, invalid Telugu words) is re-transcribed
   reusing the downloaded audio; paragraphs and the introduction
   are then redone, images are reused. Telugu transcripts get a
   constrained spelling/punctuation proofread (Advanced → YouTube
   → Clean up transcript, on by default; same length/meaning or
   the original is kept). Singing/music transcription remains
   imperfect — check the sample.
3. **Source language**: Auto (recommended) or English/Hindi/Sanskrit/
   Telugu. Tick **Sample first** for the first minutes (Advanced →
   YouTube → Sample minutes, default 10), check quality, then Resume
   with Sample unticked for the full video — download, transcript
   chunks and finished translations are reused.
4. Optional **Pre-check before starting**: duration, chapters,
   captions, estimated paragraphs and transcription + translation
   time range (metadata only; no audio/transcription).
5. **Start making my Telugu book**. Progress shows fetching audio %,
   transcribing %, translating paragraphs and book build. **Stop**
   keeps checkpoints; **Resume** continues. Advanced → YouTube also
   has: captions fast-path (off by default; clearly labelled, falls
   back to audio), transcription engine, transcript cleanup,
   show timestamps in the book, playlist cap, section minutes.

Limitations: not yet Mac-tested end-to-end. Transcription can mishear
names/words (especially Sanskrit, overlapping speech, music/noise);
the book is a draft. Private, members-only, age-restricted,
copyright/region-blocked or still-live videos may fail with a plain
message. Only use videos you have the right to use.

## Telugu scanned PDF → Text PDF (plain OCR, Web UI only)

For scanned image PDFs that are already in Telugu and only need to
become text (no translation/pratipadartha/images):

1. Open the separate **Scanned PDF → Text PDF** menu (not New Book).
2. Drag/drop or choose the scanned PDF file (file name/size/pages
   shown), or paste a PDF link. Pick the OCR language (Telugu
   default; Telugu+English, English, Hindi, Sanskrit), output
   quality/size (**Balanced** recommended; **Smaller file**; **Best
   quality**), and outputs. Optional local-LLM OCR correction is
   off by default. Plain OCR only, no translation/images.
3. Sample first (Pages 1-5), then **Start conversion**. Progress,
   log and downloads are shown; Stop/Resume reuse finished page
   checkpoints. Source → searchable-PDF file sizes are shown in the log,
   on the conversion page and in Downloads.
4. If Setup status says the Telugu (**tel**) OCR pack is missing:
   **Settings & Access → Setup status → Install Telugu OCR** on the
   Mac (one click, Homebrew `tesseract` + `tesseract-lang`), then
   Resume the same job.

Downloads show **Download fresh typed PDF** as the primary button
(clean white typed pages — no scanned dots, lines, shadows or
texture — with the original book layout preserved: headings,
paragraphs, verse, columns and page numbers at their original
block locations, and illustrations/diagrams/tables detected,
background-cleaned and placed at their original location/size;
same number of pages and page sizes, clickable PDF
outline/index, contents-page entries linked when page numbers are
detected, and a Fresh typed edition / Prev / Index / Next /
Page X of N footer — no extra index pages; OCR quality is
reported per page and garbage pages are flagged with a
correction/vision-OCR remedy), and **Download searchable PDF (original scanned look, smaller)**
as the secondary button (always generated; keeps the scan image
look), with source → output
sizes, per-page status, a first-page text preview and recent
conversions on the Scanned page — page images
re-encoded compressed (grayscale when the scan is near-grayscale;
Balanced steps compression down automatically until smaller than
the source share, unless the source is already highly compressed)
with an invisible Telugu text layer on the printed lines (Tesseract
TSV line boxes), so text selects/copies in reading order. Fresh typed PDF and a small
TXT are on by default (typed can be unticked in Outputs); Word (DOCX), EPUB, plain-text PDF (reflowed
text, not same look) and page-images ZIP are optional checkboxes,
off by default, generated only when selected. If the searchable
PDF is missing/failed, the
page shows an error with a Resume button to regenerate it (finished
OCR checkpoints are reused) instead of offering a plain PDF.
Existing scanned jobs show **Resume to generate fresh typed PDF**;
Resume reuses OCR/source checkpoints and regenerates the typed
PDF with layout/images preserved (an older typed PDF is hidden
until Resume regenerates it; pages without OCR boxes are typeset
from their text, counted in the log/report). Page order
and page breaks are preserved; headings/paragraphs are heuristic;
unreadable pages are marked honestly, never invented. Review/Search/
Chat work over the extracted text; edit text in Review and Resume to
rebuild. OCR quality depends on scan quality and the tel language
data — verify against the source before publication.

## Scanned PDF all-features (build 2026-12-09.1)
Default remains **Scanned PDF → Text PDF**: searchable same-look smaller PDF + TXT. Optional: select multiple PDFs or **Choose folder of PDFs (batch)** (queued one at a time); OCR language **Auto-detect**; Advanced cleanup/detection (blank/duplicate removal, crop margins, deskew preview, header/footer/watermark repeated-line removal, enhance faded/B/W, spell-check report, tables/columns in Markdown, rename by title, bookmarks/PDF outline); outputs Markdown/HTML/audio ZIP/chapter ZIP; Vision-model OCR checkbox. Tabs below conversion: **Side-by-side editor** (confidence colours, click word to correct, then Resume selected job), **PDF tools** (compress/split/merge/extract pages/images), **Search & history** (search converted books; editor/admin download history). Family access remains private Tailscale + role codes; no public sharing links. Limitations: heuristics can misdetect headings/duplicates/tables; watermark removal is repeated-text based, not image inpainting; audio needs a local Telugu TTS voice; vision OCR has no word confidence and digital-text pages may bypass it unless Force OCR is used in book mode settings.


Scanned-book selection: the Scanned PDF page starts with an **Already scanned books** library — searchable/filterable/sortable cards with first-page thumbnails, date/pages/size/status, one-click Select/Open, Download searchable PDF, Resume and Edit text; the last selected scanned book is remembered.

## Overall enhancements (build 2026-12-09.3-overall-enhancements)

- **Library** (sidebar/bottom nav, shortcut `g` then `l`, `/` focuses
  search): unified list of all Telugu-book, scanned PDF → Text PDF,
  website and YouTube jobs with global search and type/status/tag/
  collection/favourites filters, cards or table view, favourite toggle,
  edit tags/collection, possible-duplicate badges/groups, bulk select
  with **bulk export ZIP** and **bulk delete** (running books are
  skipped, confirmation required).
- **Dashboard**: analytics cards, recent activity, storage usage and
  job-history/ETA summary, with a link into Library.
- **Settings & Access** gains organised tabs: **Health diagnostics**
  (one click, fix guidance; existing Setup status/install buttons are
  unchanged), **Backup & Restore** (download backup ZIP; restore a ZIP
  — stop running books first), **Storage cleanup manager** (candidates
  with sizes, clean selected), **Model manager** (installed Ollama
  models with sizes/defaults and a tiny local **Test model** request),
  **Presets & templates** (save/apply/delete current New Book or
  Scanned settings; last-used settings are remembered on the device),
  **Appearance & notifications** (dark mode/system, font size, higher
  contrast — saved in localStorage; opt-in browser notifications on
  completion/failure, in-app toasts retained), and **Version &
  updates** (installed build plus local install guidance; no cloud
  update check — install the zip including `src`, preserving `.venv`
  and `web-data`, relaunch and hard-refresh).
- **Help**: searchable help, onboarding checklist, and keyboard
  shortcuts (`?` help, `/` Library search, `g`+`d/l/n/s/j/h`, `Esc`).
- **Roles**: viewer is read-only (browse/search/download/chat, Library
  viewing and bulk export); backup download, restore, cleanup, bulk
  delete, preset save/delete, model test and Library edits need the
  editor code; this Mac (localhost) is admin. Enforced server-side.
- Endpoints: `/api/library`, `/api/analytics`, `/api/storage`,
  `/api/cleanup`, `/api/backup`, `/api/restore`, `/api/diagnostics`,
  `/api/presets`, `/api/models/manager`, `/api/models/test`,
  `/api/jobs/bulk-export`, `/api/jobs/bulk-delete`.

## Productive features (build 2026-12-09.4-productive-features)

New sidebar **Productivity** page with tabs:

- **Read**: chapter/verse/paragraph reading mode, font-size slider,
  continue-reading position, mark-read progress, daily goal and streak
  (saved per book on this device), copy citation per verse.
- **Search all books**: cross-book full-text search with verse/paragraph
  filter, snippets with book/verse/page, tap a result to jump into
  Reading mode at that verse.
- **Quality queue**: flagged verses, failed/unreadable units and
  low-OCR-confidence pages across books, correction progress, bulk
  approve selected, or re-run selected books through the existing
  selective quality re-run on Resume (checkpoints reused).
- **Study & exports**: pratipadartha flashcards as Anki CSV
  (Front/Back/Tags), annotations (notes/bookmarks) and saved chat Q&A
  exports as Markdown/TXT (PDF-ready), study-notes combined export, and
  library catalog CSV/JSON.
- **Organize**: smart collections (recent/unfinished/flagged/large/
  no-images) and a bulk metadata editor (title/author/tags/collection).
- **Automate**: watch-folder/inbox auto-queue (`web-data/inbox` on the
  Mac, or upload PDFs in the UI; already-queued files are skipped by
  name+size+mtime), pause/resume all queued work, overnight-only
  schedule window, resource monitor (CPU/RAM/disk/Ollama loaded models,
  low-disk warning; queue holds under 256 MB free), and local
  auto-backup with interval/retention (runs while the app is open,
  checked when Productivity loads; secrets excluded).
- **Compare**: two books/editions diff summary — similarity, changed
  verses/paragraphs and per-field differences.

Roles are enforced server-side: viewer can read/search/export/compare;
quality actions, metadata edits, queue/inbox/autobackup changes need
the editor code; localhost is admin. Defaults and existing workflows
are unchanged. Limitations: reading position/streak are per-device
(localStorage), not synced between family devices; inbox scanning is
on-demand from the UI (no background daemon while the app is closed);
quality re-run queues whole affected books (existing selective
flagged-verse re-run), not individual verses.

## Book Studio — creation & processing (build 2026-12-09.6-book-studio-2)

New sidebar **Book Studio** page for a processed book, tabs:

- **Preflight & sample**: first-page thumbnail, OCR quality per page,
  segmentation preview (chapter/verse counts, gaps/duplicates), and
  **Approve sample** gate before a full-book run.
- **Segmentation editor**: merge/split/move verses, rename chapters,
  fix numbering. Edits save as `studio-segmentation.json` override;
  Resume rebuilds Word/PDF applying it — changed/new verses regenerate
  (fingerprint), unchanged checkpoints are reused.
- **OCR correction**: raw vs corrected page text side-by-side, tick
  edits to accept; custom dictionary CSV/JSON import/export and
  terminology-consistency check for names/terms.
- **Model A/B**: compare two processed samples side-by-side with
  mechanical scoring (completeness/script/length/placeholders — not a
  meaning-quality proof) and save a preferred model for the book.
- **Memory & glossary**: translation memory (local
  `web-data/translation-memory.json`) reused across books, save approved
  pratipadartha into it, per-book glossary overrides.
- **Consistency**: field completeness, verse-count gaps/duplicates,
  Telugu-script and term-spelling report.
- **Design studio**: layout templates (classic navy/gold, minimal,
  temple maroon, scholarly), cover colours/preview, author,
  header/footer style, preface/front matter, index/bibliography
  toggles, image gallery approve/reject/mark-regenerate (actual
  regeneration stays in Downloads). Saved design/print options are
  applied on Resume/rebuild (DOCX-first).
- **Index & volumes**: generated index from glossary/dictionary,
  bibliography, footnotes from notes, multi-volume chapter split plan.
- **Incremental**: add pages/chapters via Process more pages
  (checkpoints reused), plan a range, or reprocess only a selected
  chapter/verse range (only those verse checkpoints are cleared).
- **Print & export**: page size/margins/bleed/grayscale options saved
  for rebuild, PDF metadata, accessibility headings/bookmarks check.

Viewer is read-only (overview, OCR diff, dictionary export, terminology,
model compare, consistency, incremental plan); all edits need the editor
code; localhost is admin. Limitations: model A/B scoring is mechanical;
accepted OCR edits are saved in Book Studio and do not silently rewrite
checkpoints (use Review/Resume to rebuild); grayscale/bleed are saved
print options, not a press-ready CMYK conversion.

### Next creation/processing pack (build 2026-12-09.6-book-studio-2)

- **New Book → EPUB / DOCX / text**: import EPUB, DOCX, TXT, Markdown or
  HTML locally; headings become chapters, paragraphs become book units
  (same processing/checkpoints as webpage books).
- **Book Studio → Versions & editorial**: version snapshots of fields/
  design/print/metadata/front-back matter, diff, restore (fields via
  review overrides; Resume/rebuild to apply), draft/review/approved/
  published workflow, assignments, comments with resolution, proof
  annotations JSON/CSV import/export, change list since last build.
- **Proof & Sanskrit**: Telugu proofreading report, sandhi split view
  (pratipadartha-based or labelled heuristic), metre/akshara counts,
  speaker/entity index, parallel/interlinear Markdown/HTML export.
- **Matter & profiles**: dedication, acknowledgements, copyright/ISBN
  metadata, colophon; Phone/Kindle/Print/A4/A5/large-print export
  profiles saved to print/design settings (Phone/Kindle = reflowable
  EPUB guidance; PDF base layout remains A4).
- **Image prompts**: per-scene prompt editor, style-consistency check,
  replace cover/scene with your own PNG/JPEG/WebP image.

Viewer can read/proof/analyse/export; edits need editor code.

### Book Studio pack 3 — analysis, separation & study aids

Book Studio gains ten further tabs for a processed book. They work over
the book's existing checkpoints/fields, fully locally, and are
**read-only reports/plans** — with one exception: the separation
override editor (below) is a mutating action and needs the editor
code. A viewer can open and read every pack-3 tab but cannot save a
separation override; this Mac (localhost) is admin, as elsewhere.
Nothing in pack 3 silently rewrites, regenerates, deletes or
reclassifies book content: repairs, rebuilds and regeneration still go
through the existing Review / Resume / quality re-run / Regenerate
flows, where checkpoints are reused as documented above.

- **Confidence & repair** — a per-field confidence view (source verse,
  pratipadartha, tatparyam, vivaranam, bhavam; original/translation for
  prose) built from mechanical signals such as completeness,
  placeholders, script checks, length ratios, existing quality flags
  and OCR confidence where the engine recorded it, plus an
  **auto-repair plan**: the suggested fixes in order (for example
  re-OCR or correct a damaged source, regenerate one flagged field,
  send a verse to human review). The plan is advice only; it does not
  run repairs by itself.
- **OCR compare** — compares the OCR/text outputs available for the
  book (for example raw OCR, corrected text, a digital text layer, or
  vision OCR where present): agreement/differences, script and
  character counts, and confidence where an engine provides it, so a
  weak engine or page stands out before a long run.
- **Separation** — shows how blocks were separated into
  verse/prose versus **commentary, footnotes and speaker headings**,
  so commentary is not mistaken for a verse and a speaker line is not
  counted as one. The **separation override editor** lets an editor
  correct a block's class; viewer access stays read-only.
- **Summaries & quiz** — summaries at more than one level (shorter and
  fuller condensations drawn from the existing tatparyam / vivaranam /
  bhavam or prose translation) and a **study quiz** generated from the
  book's own fields for revision.
- **Transliteration** — **IAST** transliteration of the
  Devanagari/Telugu-lipi verse with a plain **pronunciation** reading
  aid, for readers who do not read either script.
- **Concordance** — word/term occurrences across the book's fields
  with verse/paragraph references and counts, to find every place a
  name or term appears.
- **Duplicates** — exact and near-duplicate verses/paragraphs grouped
  together, which can reveal double-scanned pages or repeated
  segmentation — or a genuine refrain.
- **Readability** — a readability report (sentence/word length, long
  sentences, script mixing) per chapter/book, to spot passages that
  read unusually hard.
- **Tables & figures** — a report of detected tables, figures,
  captions and image placements, including items that look like they
  are missing a caption or were not carried into the book.
- **Audio sync** — an **audio sync manifest** mapping
  chapters/verses/paragraphs to narration audio with timings, plus a
  **pronunciation glossary** (term, IAST, pronunciation) to help a
  narrator or local text-to-speech say names and terms consistently.

**Honest limits — heuristics and estimates, not proof.** Field
confidence is a heuristic score, not a probability that a meaning is
correct: a fluent, well-formed but wrong tatparyam can score well, and
only the sample-first check and human review judge meaning. The
auto-repair plan suggests; it does not verify that a repair worked.
OCR agreement does not prove either engine read the page correctly,
and some engines (vision OCR, a digital text layer) provide no word
confidence to compare. Separation is pattern-based (numbering, speaker
and footnote markers, position), so commentary quoting a verse, an
unmarked footnote or an unusual speaker heading can be misclassified —
that is what the override editor is for. Summary levels condense
existing fields, so an error in tatparyam/vivaranam/bhavam carries
into the summary and into quiz questions/answers; treat the quiz as a
study aid and check answers against the verse. IAST is table-based and
pronunciation is approximate: sandhi, stress, anusvara realisation and
regional variation are not fully captured. The concordance tokenises
heuristically, so sandhi, compounds and inflected forms appear as
separate entries while identical spellings with different meanings
merge into one. Duplicate detection uses a similarity threshold —
repeated refrains and parallel verses in scripture are legitimately
similar, so nothing is deleted automatically. Readability figures are
relative estimates, not a validated Telugu reading-grade level.
Table/figure detection is heuristic: a scanned table can be missed
and formatted prose can be mistaken for one; the report is not a
guarantee that table contents were extracted. Audio-sync timings are
estimates unless real narration timestamps exist, the manifest does
not itself create or word-align audio, and glossary pronunciations
inherit the transliteration limits above.


## Archive OCR redirect + checkpoints (build 2026-12-18.7)

Archive djvu.txt downloads redirect from archive.org to a storage
host (ia*.us.archive.org); redirects are now followed hop by hop,
each hop required to be https on archive.org/*.archive.org and to
resolve to public IPs only, and the final host/status is logged.
OCR checkpoints are per page and fingerprinted with DPI, OCR
languages, split mode, preprocessing version, Force OCR, source
language, Archive OCR mode/URL, Archive availability and the Archive
text hash -- changing any of them (or Archive text becoming
reachable after a failed fetch) redoes OCR and, when the raw text
changes, correction. The selected page range is not in the
fingerprint, so Process-more-pages reuses finished pages. Every job
logs a Job options summary (build, pages, source, OCR languages,
DPI, split, Archive mode, models, workers). The OCR quality gate
evaluates body segments only (front matter excluded) and logs every
denominator; sample body pages, not cover/publisher leaves.

## Archive OCR quality (build 2026-12-17.6)

For Archive.org sources, Advanced -> Archive OCR **Auto** (default)
cross-checks local OCR against Archive's full OCR text per leaf and
uses the cleaner text only when clearly better (Prefer/Off also
available); the choice and scores are logged per page and the source
note/report say Archive OCR was cross-checked. Hindi instructions +
Sanskrit mantras: leave OCR languages blank -- warn/bad pages
cross-check hin vs san+hin (psm 6/4) by deterministic score. Small
landscape pocket-book pages are upscaled with a white border.
Publisher/printer/price/shop-ad front/back matter is excluded from
body chapters, adjacent duplicate lines/paragraphs/sentences are
dropped, and ॐ misreads (3%/३») are repaired only in mantra context
-- doubtful mantras are marked, never completed. The report's
`ocr_quality` counts unreadable/garbage/unclear markers; warn/fail
means the sample does not pass yet.

## OCR garbage gate (build 2026-12-17.5)

Landscape pages are split only when a real centre gutter exists, so a
wide small-format single page is not cut in half. After segmentation,
mostly-garbled OCR stops before generation with Web UI remedies;
individual garbled paragraphs are marked unreadable instead of being
translated into invented prose. Archive.org PDF-link Pre-check shows
the clean title, detected language (e.g. Hindi for Hindi instructions
+ Sanskrit mantras), leaf count and whether Archive full OCR text
exists as a fallback reference. Raw OCR checkpoints from older
preprocessing are not reused.

## Handwritten notes → Text PDF (.31)

Text PDF only → **What are you converting?** → Printed book /
Handwritten notes / Mixed printed + handwritten (default Printed,
unchanged). Handwritten supports Telugu, English, Sanskrit and
Hindi (plus Auto per page); script is preserved (Telugu/Latin/
Devanagari), no translation. Vision OCR gemma4:26b is primary,
Surya cross-checks, Tesseract is tie-break only; uncertain words
are marked `[unclear: ...]`. Sample first 2–5 pages, check the
unclear count, then tick Sample approved for the full run.

## All options in one app (.55) + Real Video live progress (.56)

Home and the side menu now show **all** options together: **1. Telugu Book**,
**2. Scanned PDF → Text PDF only**, **3. Real Video from Telugu script**
(photorealistic AI video, not cartoon), plus My Books, Progress, Telemetry,
Chat, Review, Tools/Library, Settings and Help. Nothing was removed.
The one command (`./run.sh` Mac / `.\run.bat` Windows) starts both the book
Web UI (8765) and the Real Video maker (8770, opened from the Real Video menu).


### Real Video progress (.56)

While a video is being made, the Real Video page shows a live progress bar
with **percent, current stage** (downloading/loading the AI model,
generating/rendering each scene, joining scenes, adding subtitles/audio),
**scene x/y, elapsed time and ETA**, updating every few seconds even during
the first model download and long scene generation. The same
`Progress …% · stage · scene x/y · elapsed … · ETA …` line is written to the
log as a heartbeat, with the downloaded model-cache size during the first
download. ETA is "estimating…" until scene generation gives a measured rate.
Do not stop/restart a running video job to install an update — let it finish
(or stop it deliberately), then install, preserving `.venv`/`web-data`.

## Real Video speed + resume (.57)

A 60-second video taking over an hour was the old settings: every scene
used 50 diffusion steps at 832x480 (81 frames), plus CPU offload on the
Mac GPU. Now choose **Speed / quality** in the Real Video page:

- **Fast** — 12 steps, smallest clip upscaled. Use for a first test.
- **Balanced (default)** — 20 steps, 640x368 for 16:9, 49 frames per
  scene, upscaled on render: about 7x less diffusion work than Quality.
- **Quality** — the old 50-step 832x480 settings; 60s can take >1 hour.

Finished scenes are checkpointed under `web-data/video-checkpoints/`.
If you stop and run the **same script with the same settings** again,
completed scenes are reused (log: "reused from checkpoint"); only the
scene that was in progress is redone. Changing preset/length/aspect
starts separate checkpoints. Note: scenes finished by the old .55/.56
run were in a temporary folder and cannot be reused by .57.

## Real Video tracking, logging + quality (.58)

The Real Video page is now a dashboard: **stage, scene x/y, diffusion
step x/y, speed (steps/min and s/step), elapsed, ETA, scenes done/left,
reused-checkpoint count, preset/device and model**, plus a **scene card
per scene** (waiting/generating/rendering/done/reused) with a **preview
frame** for each finished scene. A detailed timestamped log is written to
`web-data/video-checkpoints/<job>/video.log` (downloadable from the page;
`progress.json` beside it holds the live snapshot), including the full
photoreal prompt and negative prompt for every scene. Prompts now specify
camera move per scene, ARRI/85mm live-action look, authentic South Indian
clothing/architecture, correct hands/faces and real fire/water/smoke
physics, with a stronger anti-cartoon/anti-morphing negative prompt;
Balanced guidance 5.5 / Quality 6.0, higher-quality render (CRF 17/15,
medium preset, mild sharpening). No cartoon/backdrop/still fallback.


> Build .59: Real Video progress fix — launchers replace any old video server on port 8770, progress shows immediately on upload through the main app. Quit old launcher, install, relaunch, hard-refresh, verify footer .59.


Real Video (.61): **Previous videos** list under the maker shows earlier creations with scenes done; **Resume / finish this video** reuses checkpointed scenes (no re-upload, no regeneration) and only joins/subtitles/audio. If Make shows a red choose-script message, select the .docx in step 1 first.

## Real Video narration, music, shots (.62)
Fixes the useless .61 output (two clips looped 30s each, inaudible drone,
no visible subtitles): short shots with varied prompt/seed/framing and
smooth slow-motion instead of looping, required Telugu narration
(preflight before generation), audible tanpura-style background music
mixed under narration, Pillow-burned short subtitle cues, and a final
quality check (streams, duration, audio mean volume, subtitle frame
diff) that fails loudly instead of delivering a silent looping video.

### Real Video context + preview gate (.64)

Compared with the Muse benchmark video (120s, vertical 9:16, one consistent
seeker with glowing heart in a dark indigo/gold cosmic temple, calm
narration): default is now vertical 9:16, 120s, same character/world/seed
in every shot, symbolic context-matched story shots (rope/snake, mirror,
seasons, wheel, bondage/release), plain benchmark-style subtitles, and calm
narration (slow voice rate, sentence pauses, length auto-extends instead of
speeding the voice up; script timestamps are never spoken/subtitled).
Selectable local models: Wan 2.2 TI2V-5B (RECOMMENDED default, 720p/24fps
realistic motion, fits M2 Max 64GB, first download large), Wan 2.1 14B (best
local quality, very slow - preview first, full video overnight), Wan 2.1 1.3B
(draft only - too weak for realistic final video), LTX-Video, CogVideoX-5B.
Context planning: the local LLM (gemma4:31b via Ollama) reads the whole
Telugu script and plans one context-matched visual action per shot with one
consistent character/world (plan.json in the checkpoint folder; keyword
planner fallback if Ollama is off). Preview approval gate: press
'1. Plan scenes + preview one shot', watch the single generated shot, then
'2. Approve preview & make full video' (preview shot reused). Balanced is
32 steps at 432x768 vertical; Quality 50 steps native 720p-class.
Honest limit: no local model fully equals the Muse cloud benchmark; judge
the preview shot before committing hours to a full video.


### Real Video crash recovery (.65)
Generation runs in a separate worker process; jobs/progress persist in `web-data/video-jobs/` + checkpoint `progress.json`. If the video server/worker crashes (OOM), it auto-restarts and auto-resumes once reusing checkpointed scenes — no endless HTTP 502. If recovery fails, Previous videos → Resume.


### Real Video speed (.66)
A 2-minute video took 7+ hours at the old Balanced settings (20 shots x
32 steps x 97 frames x 432x768 on Wan 2.2 5B). Presets are recalibrated
from that measured run, with an honest estimate shown in the Real Video
page before you press Make: Fast (14 steps, 288x512, 12s shots) ~15-25 min
for 2 min; Balanced default (20 steps, 288x512 upscaled, 10s shots)
~35-60 min; Quality (32 steps, 432x768, 8s shots) ~4-5 hours. Wan 14B is
~3x slower again. Preview one shot first; new .66 checkpoints (shot plan
changed, old .65 clips are not reused).

### Real Video resume honesty (.67)
Previous videos now distinguishes current (.66/.67) checkpoints from older
ones. Current: Resume/Approve reuses the exact checkpoint folder (done or
preview scenes are not regenerated). Older (pre-.66, e.g. the 7+ hour .65
run): old scenes are NOT reused because the shot plan changed in .66, and
the button says so - 'Start fresh - preview one shot first'; it generates
only one preview shot, and the full video (Balanced ~35-60 min for 2 min)
starts only after you approve that preview in Previous videos. An
older-build job is also never auto-resumed into a fresh full generation
after a restart.
