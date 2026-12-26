"""Fails if a "small" change makes search worse. Needs Qdrant running with both collections
loaded (run w3_s6_ingest and w3_s9_find_help first)."""
from ticketlab.evaluate import evaluate
from ticketlab.kb import load_questions
from ticketlab.search import find_help, search_articles
from ticketlab.store import get_client


def test_find_help_quality():
    client = get_client()
    r = evaluate("find_help", lambda q: find_help(client, q).articles, load_questions())
    assert r.hit_rate >= 0.95, r.misses
    assert r.mrr >= 0.90


def test_hybrid_recall_is_not_below_dense():
    client, questions = get_client(), load_questions()
    hybrid = evaluate("hybrid", lambda q: search_articles(client, q, mode="hybrid"), questions)
    dense = evaluate("dense", lambda q: search_articles(client, q, mode="dense"), questions)
    assert hybrid.recall >= dense.recall
