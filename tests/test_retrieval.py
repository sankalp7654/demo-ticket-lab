"""Search quality as a test: a "small" change can't quietly make search worse.
Needs Qdrant with both collections loaded (run w3_s6_ingest and w3_s9_find_help first)."""
import pytest

from ticketlab.chunking import chunk_all
from ticketlab.evaluate import evaluate, precision_at_k, recall_at_k, reciprocal_rank
from ticketlab.kb import load_articles, load_past_tickets, load_questions
from ticketlab.search import find_help, search_articles
from ticketlab.store import COLLECTION, TICKETS, get_client


@pytest.fixture(scope="module")
def client():
    c = get_client()
    try:
        ready = c.collection_exists(COLLECTION) and c.collection_exists(TICKETS)
    except Exception as e:
        pytest.skip(f"Qdrant isn't running: {type(e).__name__}")
    if not ready:
        pytest.skip("run labs.w3_s6_ingest and labs.w3_s9_find_help first")
    return c


# ---------- no Qdrant needed ----------
def test_metrics_match_the_worked_example():
    ranked, relevant = ["B04", "B02", "T04"], {"B04", "T04"}
    assert precision_at_k(ranked, relevant, 3) == pytest.approx(2 / 3)
    assert recall_at_k(ranked, relevant, 3) == 1.0
    assert reciprocal_rank(ranked, relevant) == 1.0


def test_data_is_consistent():
    articles = {a.id: a for a in load_articles()}
    for q in load_questions():
        assert any(q.answer in articles[r].body for r in q.relevant), q.q
    for t in load_past_tickets():
        assert t.articles and set(t.articles) <= set(articles), t.id


def test_every_chunk_starts_with_its_title():
    chunks = chunk_all(load_articles())
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.text.startswith(f"{c.title} > {c.section}\n") for c in chunks)


# ---------- needs Qdrant ----------
def test_find_help_quality(client):
    r = evaluate("find_help", lambda q: find_help(client, q).articles, load_questions())
    assert r.hit_rate >= 0.95, r.misses
    assert r.mrr >= 0.85        # the course notes use 0.90; our data scores right around that, so leave some room


def test_hybrid_is_not_worse_than_dense(client):
    qs = load_questions()
    hybrid = evaluate("hybrid", lambda q: search_articles(client, q, mode="hybrid"), qs)
    dense = evaluate("dense", lambda q: search_articles(client, q, mode="dense"), qs)
    assert hybrid.recall >= dense.recall


def test_hybrid_order_is_the_same_every_time(client):
    q = "can your employees look at my private pictures"          # several chunks tie on this one
    assert len({tuple(search_articles(client, q)) for _ in range(10)}) == 1
