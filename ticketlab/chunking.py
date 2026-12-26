"""Four ways to cut a document into chunks (section 5 of the notes)."""
import re
from dataclasses import dataclass, field

from .embed import embed_texts
from .kb import Article


@dataclass(frozen=True)
class Chunk:
    id: str                   # "B03#2"
    article_id: str
    title: str
    section: str
    text: str                 # what we embed AND what we show
    meta: dict = field(default_factory=dict)


# ---------- strategy 1: fixed size ----------
def chunk_fixed(text: str, size: int = 400, overlap: int = 80) -> list[str]:
    step = size - overlap
    return [text[i:i + size] for i in range(0, max(len(text) - overlap, 1), step)]


# ---------- strategy 2: recursive ----------
def chunk_recursive(text: str, max_chars: int = 600, seps=("\n\n", "\n", ". ", " ")) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    if not seps:                                   # no boundary left: hard cut
        return chunk_fixed(text, max_chars, 0)
    sep, *rest = seps
    chunks, current = [], ""
    for piece in text.split(sep):
        candidate = f"{current}{sep}{piece}" if current else piece
        if len(candidate) <= max_chars:            # still fits: keep growing this chunk
            current = candidate
            continue
        if current:
            chunks.append(current)
        if len(piece) > max_chars:                 # one piece alone is too big: try a smaller separator
            chunks.extend(chunk_recursive(piece, max_chars, tuple(rest)))
            current = ""
        else:
            current = piece
    if current:
        chunks.append(current)
    return [c.strip() for c in chunks if c.strip()]


# ---------- strategy 3: semantic ----------
def chunk_semantic(text: str, threshold: float = 0.5, max_chars: int = 700) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    vecs = embed_texts(sentences)                      # unit length, so dot product = cosine
    chunks, current = [], sentences[0]
    for prev, nxt, sentence in zip(vecs, vecs[1:], sentences[1:]):
        if float(prev @ nxt) < threshold or len(current) + len(sentence) > max_chars:
            chunks.append(current)                     # meaning jumped: start a new chunk
            current = sentence
        else:
            current += " " + sentence
    chunks.append(current)
    return chunks


# ---------- strategy 4: use the article's own sections (the one we use) ----------
def chunk_article(a: Article, max_chars: int = 700) -> list[Chunk]:
    chunks = []
    for sec in re.split(r"\n(?=## )", a.body):              # split before every "## heading"
        lines = sec.splitlines()
        if lines[0].startswith("## "):
            section, body = lines[0][3:].strip(), "\n".join(lines[1:])
        else:                                               # text before the first "##"
            section, body = "Overview", "\n".join(l for l in lines if not l.startswith("# "))
        for piece in chunk_recursive(body, max_chars):
            chunks.append(Chunk(
                id=f"{a.id}#{len(chunks)}", article_id=a.id, title=a.title, section=section,
                text=f"{a.title} > {section}\n{piece}",        # ← context in every chunk
                meta={"area": a.area, "platforms": a.platforms, "plans": a.plans, "updated": a.updated},
            ))
    return chunks


def chunk_all(articles: list[Article], max_chars: int = 700) -> list[Chunk]:
    return [c for a in articles for c in chunk_article(a, max_chars)]
