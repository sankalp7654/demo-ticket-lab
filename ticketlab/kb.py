"""Load the knowledge base from data/: articles, past tickets and test questions."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Article:
    id: str
    title: str
    area: str                 # billing, technical, account or other
    platforms: list[str]      # ["all"] or some of web, android, ios
    plans: list[str]          # ["all"] or some of free, plus, family, pro
    updated: str              # YYYY-MM-DD
    body: str                 # the Markdown below the frontmatter


@dataclass(frozen=True)
class PastTicket:
    id: int
    text: str
    resolution: str
    articles: list[str]       # the articles that solved it, e.g. ["B02"]


@dataclass(frozen=True)
class Question:
    q: str
    relevant: list[str]       # articles that answer it
    kind: str
    answer: str               # a phrase from the article that answers it


def _as_list(value: str) -> list[str]:
    return [v.strip() for v in value.split(",")]


def parse_article(raw: str) -> Article:
    _, front, body = raw.split("---\n", 2)                     # frontmatter sits between two --- lines
    meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
    return Article(id=meta["id"], title=meta["title"], area=meta["area"],
                   platforms=_as_list(meta["platforms"]), plans=_as_list(meta["plans"]),
                   updated=meta["updated"], body=body.strip())


def load_articles(folder: Path = DATA_DIR / "help_center") -> list[Article]:
    return [parse_article(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.md"))]


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_past_tickets(path: Path = DATA_DIR / "past_tickets.jsonl") -> list[PastTicket]:
    tickets = []
    for row in _read_jsonl(path):
        # "...refunded web charge (B02)." → ["B02"]. An explicit "article_id" field wins (exercise 5).
        found = [row["article_id"]] if "article_id" in row else re.findall(r"\b[ABOT]\d{2}\b", row["resolution"])
        tickets.append(PastTicket(row["id"], row["text"], row["resolution"], list(dict.fromkeys(found))))
    return tickets


def load_questions(path: Path = DATA_DIR / "eval_questions.jsonl") -> list[Question]:
    return [Question(**row) for row in _read_jsonl(path)]
