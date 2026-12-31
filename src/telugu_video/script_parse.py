"""Parse a Telugu script from .docx / .txt / .md into scenes.

Script conventions (all optional except narration text):
  - First Heading 1 (or first short line)  -> video title
  - Heading 2, or a line like "దృశ్యం 1: ..." / "Scene 1: ..." -> new scene
  - "[దృశ్యం: ...]" / "[Visual: ...]"      -> visual description (not spoken)
  - "పాత్ర పేరు: మాటలు"                    -> speaker line (name shown, words spoken)
  - Blank line                              -> scene break if scene already has text
Plain paragraphs with no markers are auto-split into scenes by length.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from pathlib import Path

SCENE_RE = re.compile(r"^(?:దృశ్యం|సీన్|scene)\s*\d*\s*[:\-–.]?\s*(.*)$", re.I)
VISUAL_RE = re.compile(r"^\[\s*(?:దృశ్య వివరణ|దృశ్యం|visual|image|చిత్రం)\s*[:\-]\s*(.+?)\s*\]$", re.I)
SPEAKER_RE = re.compile(r"^([^\s:：]{1,30}(?:\s[^\s:：]{1,20})?)\s*[:：]\s+(.+)$")
SENTENCE_RE = re.compile(r"(?<=[.!?।॥])\s+")


@dataclass
class Line:
    speaker: str
    text: str


@dataclass
class Scene:
    title: str = ""
    visual: str = ""
    lines: list[Line] = field(default_factory=list)

    @property
    def narration(self) -> str:
        return " ".join(l.text for l in self.lines).strip()

    @property
    def subtitle(self) -> str:
        parts = []
        for l in self.lines:
            parts.append(f"{l.speaker}: {l.text}" if l.speaker else l.text)
        return "\n".join(parts)


@dataclass
class Script:
    title: str
    scenes: list[Scene]


def _paragraphs_docx(path: Path) -> list[tuple[str, str]]:
    from docx import Document  # python-docx
    doc = Document(str(path))
    out = []
    for p in doc.paragraphs:
        text = p.text.strip()
        style = (p.style.name or "") if p.style else ""
        out.append((style, text))
    # tables: read cell text row-wise as narration
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                out.append(("", " ".join(cells)))
    return out


def _paragraphs_text(path: Path) -> list[tuple[str, str]]:
    out = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if line.startswith("# "):
            out.append(("Heading 1", line[2:].strip()))
        elif line.startswith("## "):
            out.append(("Heading 2", line[3:].strip()))
        else:
            out.append(("", line))
    return out


def parse_script(path: str | Path, max_chars_per_scene: int = 220) -> Script:
    path = Path(path)
    paras = _paragraphs_docx(path) if path.suffix.lower() == ".docx" else _paragraphs_text(path)
    title = ""
    scenes: list[Scene] = []
    cur: Scene | None = None

    def ensure() -> Scene:
        nonlocal cur
        if cur is None:
            cur = Scene()
            scenes.append(cur)
        return cur

    for style, text in paras:
        if not text:
            if cur is not None and cur.lines:
                cur = None  # blank line = scene break
            continue
        low = style.lower()
        if "heading 1" in low or low == "title":
            if not title:
                title = text
                continue
            cur = Scene(title=text); scenes.append(cur); continue
        if "heading" in low:
            cur = Scene(title=text); scenes.append(cur); continue
        m = VISUAL_RE.match(text)
        if m:
            ensure().visual = m.group(1).strip()
            continue
        m = SCENE_RE.match(text)
        if m and len(text) < 120:
            cur = Scene(title=m.group(1).strip()); scenes.append(cur); continue
        if not title and not scenes and len(text) <= 60 and not SENTENCE_RE.search(text):
            title = text
            continue
        scene = ensure()
        sm = SPEAKER_RE.match(text)
        # speaker only if the name part has no sentence punctuation and is short
        if sm and not re.search(r"[.!?।,]", sm.group(1)) and len(sm.group(1)) <= 25:
            scene.lines.append(Line(sm.group(1).strip(), sm.group(2).strip()))
        else:
            scene.lines.append(Line("", text))

    scenes = [s for s in scenes if s.narration or s.visual]
    if not scenes:
        raise ValueError("No narration text found in the document. Add Telugu paragraphs and try again.")
    scenes = _split_long(scenes, max_chars_per_scene)
    return Script(title=title or "తెలుగు కథ", scenes=scenes)


def _split_long(scenes: list[Scene], max_chars: int) -> list[Scene]:
    out: list[Scene] = []
    for s in scenes:
        if len(s.narration) <= max_chars:
            out.append(s); continue
        chunks: list[Line] = []
        size = 0
        first = True
        for line in s.lines:
            for sent in SENTENCE_RE.split(line.text):
                sent = sent.strip()
                if not sent:
                    continue
                if size + len(sent) > max_chars and chunks:
                    out.append(Scene(title=s.title if first else "", visual=s.visual if first else "", lines=chunks))
                    first = False; chunks = []; size = 0
                chunks.append(Line(line.speaker, sent)); size += len(sent)
        if chunks:
            out.append(Scene(title=s.title if first else "", visual=s.visual if first else "", lines=chunks))
    return out


def allocate_durations(scenes: list[Scene], target_seconds: float,
                       title_seconds: float = 3.0, end_seconds: float = 2.5) -> list[float]:
    """Scene durations (excluding title/end cards) summing to target - cards."""
    body = max(5.0, target_seconds - title_seconds - end_seconds)
    weights = [max(12, len(s.narration)) for s in scenes]
    total = sum(weights)
    durs = [body * w / total for w in weights]
    # enforce a readable minimum, then renormalise
    durs = [max(2.5, d) for d in durs]
    scale = body / sum(durs)
    return [d * scale for d in durs]
