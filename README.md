# Sanskrit / Hindi / English PDF → Telugu Book (Fully Local)

Convert a scanned or digital Sanskrit, Hindi or English book into a
complete Telugu book, fully locally.

- **Sanskrit** (default in the Web UI): verse mode. Every verse is
  presented in this order:

**Devanagari original → Verse in Telugu lipi → Pratipadartha → Tatparyam
→ Vivaranam (context-aware, longer) → Bhavam (short essence) → honesty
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
pip install -r requirements-images.txt    # optional: local images (SDXL)
pip install -e .                          # gives the `telugu-book` command
```

After one-time setup, verify everything in the Web UI **Setup status**
panel (below) before a long run.

## Web interface + chatbot (the way to use it)

**Everything is done from the Web UI.** No command prompt is needed for
processing a book: every processing option is in the browser, with basic
options visible and the rest under **Advanced options**. The command line
remains only as a developer alternative (see the end of this README).

Double-click **Start Telugu Book.command** in the project folder. It
starts the local web server and opens <http://127.0.0.1:8765> in the
browser. Leave that server window open while using the page; no typing
in Terminal is needed.

### Monitor from other devices (same Wi-Fi)

The Web UI is also reachable from a phone, tablet or another computer on
the **same Wi-Fi**, so jobs can be monitored and controlled without
logging into the Mac. On the Mac, the **Access from other devices** card
(and the launcher window) shows the address, for example
`http://Sarats-MacBook-Pro.local:8765` or `http://192.168.1.20:8765`,
plus a short **access code**. Open that address on the other device and
enter the code once; it is remembered in a cookie. On the Mac itself no
code is needed. **Regenerate access code** in that card invalidates the
old code and cookies. If macOS asks whether to allow incoming
connections, click **Allow**.

Same Wi-Fi only: do **not** port-forward or otherwise expose this to the
internet, and do not share the code outside your home network. Anyone
with the code can control jobs and download outputs.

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
   backend/model, installed Ollama models, and image packages. Click
   **Recheck** after changing model/backend/URL/language settings.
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
Resume the same job with a larger Maximum paragraphs.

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
tick **Sample mode** (pages 1–5 unless Pages is set) or set Pages and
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
  must be judged on the sample. Setup status in the Web UI shows whether the selected local
  model/backend is reachable.
- Image generation needs the one-time SDXL download; if it fails for a verse,
  that image is skipped and the book continues. Cover/scene images use a
  traditional Indian miniature-style prompt, DPM++ Karras scheduler, 28 steps and
  guidance 6.5; changing the image-quality version regenerates cover/scene
  images once on resume while text checkpoints are reused.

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


Speed (prompt version 17): Sanskrit verse generation defaults to **single-call mode** — one LLM call returns pratipadartha, tatparyam, vivaranam, bhavam and note as JSON, with the verse/context/hints sent once instead of repeated across five calls. The reply must pass the same validation gates (complete token coverage, long-compound splits, no tautology/grammar labels, connected-prose tatparyam, vivaranam longer than tatparyam, bhavam shorter); after one retry an invalid reply falls back to the older per-field generation. **Quality review defaults to flagged only**: the draft-review-revise call runs only when mechanical quality flags fire; choose Full review in Advanced options to review every verse (slower), or No review. Completed prompt-16 correction/generation checkpoints are kept on Resume, so upgrading mid-book only speeds up unfinished verses.

Human review workflow: in the web UI, open a processed verse/paragraph, edit its fields (Devanagari/Telugu/pratipadartha/tatparyam/vivaranam/bhavam/note for Sanskrit; original paragraph/Telugu translation/note for Hindi/English), tick Reviewed, Save review, then Resume to rebuild Word/PDF. Edits are stored in `output/review-overrides.json` and applied over draft checkpoints without overwriting them.

Auto-flag + selective re-run: after generation every verse is checked for mechanical quality flags (missing/placeholder fields, pratipadartha tautology/grammar label/mixed script, word-list or transliteration-copy tatparyam, copied/too-short vivaranam, too-long bhavam, damaged source). Flagged verses are listed in `output/quality-flags.json` and shown with ⚠ in Human review. With a **Quality model** chosen in the Web UI, only flagged verses are regenerated once with that model and the version with fewer flags is kept; unflagged verses are not regenerated, source-damage flags are not re-run, and Resume does not repeat an attempted re-run. Example for a large book: fast MoE main model + dense quality model in the two dropdowns. Flags cannot prove a meaning correct; remaining flagged verses are the human-review queue.

## Developer alternative: command line

The CLI (`telugu-book`) remains for developers and automated tests only;
it is not needed to use the tool. Every user-facing CLI processing option
has a Web UI equivalent above. Server launch settings (host/port/data
folder) and the CLI output folder are the only non-UI items: in the Web
UI the job folder and downloads are managed for you, and Setup status
replaces the CLI setup check.
