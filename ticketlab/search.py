"""Everything that reads from Qdrant: dense, keyword and hybrid search, filters, find_help()."""
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from .embed import embed_query, sparse_model
from .store import COLLECTION, TICKETS


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    article_id: str
    title: str
    section: str
    text: str
    score: float


@dataclass(frozen=True)
class SimilarTicket:
    id: int
    text: str
    resolution: str
    score: float
    articles: list[str]


@dataclass(frozen=True)
class HelpResult:
    articles: list[str]              # best first, e.g. ["B02", "B03"]
    chunks: list[Hit]                # the best chunk of each article
    similar: list[SimilarTicket]


def make_filter(area=None, platform=None, plan=None, updated_after=None) -> models.Filter | None:
    must = []
    if area:
        must.append(models.FieldCondition(key="area", match=models.MatchValue(value=area)))
    if platform:      # article is for this platform, or for every platform
        must.append(models.FieldCondition(key="platforms", match=models.MatchAny(any=[platform, "all"])))
    if plan:
        must.append(models.FieldCondition(key="plans", match=models.MatchAny(any=[plan, "all"])))
    if updated_after:
        must.append(models.FieldCondition(key="updated", range=models.DatetimeRange(gte=updated_after)))
    return models.Filter(must=must) if must else None


def _sparse_query(text: str) -> models.SparseVector:
    s = next(iter(sparse_model().query_embed(text)))
    return models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())


def search(client: QdrantClient, query: str, *, mode: str = "hybrid", limit: int = 5,
           query_filter: models.Filter | None = None, collection: str = COLLECTION) -> list[Hit]:
    if mode == "dense":              # meaning
        res = client.query_points(collection, query=embed_query(query).tolist(), using="dense",
                                  query_filter=query_filter, limit=limit)
    elif mode == "keyword":          # exact words
        res = client.query_points(collection, query=_sparse_query(query), using="bm25",
                                  query_filter=query_filter, limit=limit)
    elif mode == "hybrid":           # both, merged by rank
        res = client.query_points(
            collection,
            prefetch=[
                models.Prefetch(query=embed_query(query).tolist(), using="dense", filter=query_filter, limit=20),
                models.Prefetch(query=_sparse_query(query), using="bm25", filter=query_filter, limit=20),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),       # merge by rank
            limit=40,                # everything both lists found; we cut to `limit` below
        )
        # RRF gives many chunks exactly the same score, and Qdrant returns ties in random order.
        # Sorting ties by chunk id gives the same result on every run.
        res.points = sorted(res.points, key=lambda p: (-p.score, p.payload["chunk_id"]))[:limit]
    else:
        raise ValueError(f"unknown mode {mode!r}: use dense, keyword or hybrid")
    return [Hit(chunk_id=p.payload["chunk_id"], article_id=p.payload["article_id"], title=p.payload["title"],
                section=p.payload["section"], text=p.payload["text"], score=p.score) for p in res.points]


def search_articles(client: QdrantClient, query: str, *, mode: str = "hybrid", k: int = 3,
                    query_filter: models.Filter | None = None, collection: str = COLLECTION) -> list[str]:
    """Article ids, best first. Several chunks can come from one article, so fetch extra and dedupe."""
    hits = search(client, query, mode=mode, limit=max(20, k * 4), query_filter=query_filter, collection=collection)
    return list(dict.fromkeys(h.article_id for h in hits))[:k]


def similar_tickets(client: QdrantClient, text: str, *, limit: int = 3, min_score: float = 0.75) -> list[SimilarTicket]:
    res = client.query_points(TICKETS, query=embed_query(text).tolist(), using="dense",
                              limit=limit, score_threshold=min_score)      # drop weak matches
    return [SimilarTicket(p.payload["id"], p.payload["text"], p.payload["resolution"], p.score, p.payload["articles"])
            for p in res.points]


def find_help(client: QdrantClient, ticket: str, *, k: int = 3,
              query_filter: models.Filter | None = None) -> HelpResult:
    """Hybrid search over articles + similar resolved tickets. Articles that a close past
    ticket points to go to the top (customers' own words beat ours)."""
    similar = similar_tickets(client, ticket)
    ranked = search_articles(client, ticket, mode="hybrid", k=k + 2, query_filter=query_filter)
    boosted = [a for t in similar for a in t.articles]               # e.g. ["B02"] from "(B02)"
    articles = list(dict.fromkeys(boosted + ranked))[:k]             # dedupe, keep order

    # Best chunk of EACH chosen article. A filter on article_id keeps the search inside it,
    # so a Hinglish ticket still gets the right English paragraph.
    chunks = []
    for article_id in articles:
        only_this = models.Filter(must=[
            models.FieldCondition(key="article_id", match=models.MatchValue(value=article_id))])
        chunks += search(client, ticket, mode="hybrid", limit=1, query_filter=only_this)
    return HelpResult(articles, chunks, similar)
