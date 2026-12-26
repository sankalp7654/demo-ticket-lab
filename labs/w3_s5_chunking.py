"""Section 5: six ways to chunk the same articles. Is the answer in the top 3 chunks? Needs Qdrant."""
from itertools import groupby

from ticketlab.chunking import Chunk, chunk_article, chunk_fixed, chunk_recursive, chunk_semantic
from ticketlab.kb import Article, load_articles, load_questions
from ticketlab.search import search
from ticketlab.store import create_collection, get_client, ingest


def as_chunks(name: str, texts: list[str]) -> list[Chunk]:
    return [Chunk(id=f"{name}/{i}", article_id="-", title="-", section="-", text=t) for i, t in enumerate(texts)]


def strategies(articles: list[Article]) -> dict[str, list[Chunk]]:
    by_area = groupby(sorted(articles, key=lambda a: a.area), key=lambda a: a.area)
    texts = {
        "one_big_doc": ["\n\n".join(a.body for a in group) for _, group in by_area],      # like 4 long PDFs
        "whole_article": [a.body for a in articles],
        "fixed_200": [c for a in articles for c in chunk_fixed(a.body, 200, 40)],
        "recursive_600": [c for a in articles for c in chunk_recursive(a.body, 600)],
        "semantic": [c for a in articles for c in chunk_semantic(a.body)],
    }
    return {name: as_chunks(name, t) for name, t in texts.items()} | {
        "sections+title": [c for a in articles for c in chunk_article(a)]}


if __name__ == "__main__":
    client = get_client()
    questions = load_questions()
    print(f"{'strategy':<15} {'chunks':>6} {'avg chars':>9}  {'answer in top 3':>15}  {'chars sent':>10}")
    for name, chunks in strategies(load_articles()).items():
        collection = "lab_chunks_" + name.replace("+", "_")
        create_collection(client, collection, recreate=True)
        ingest(client, chunks, collection)
        found = sent = 0
        for q in questions:
            hits = search(client, q.q, mode="dense", limit=3, collection=collection)
            found += any(q.answer in h.text for h in hits)
            sent += sum(len(h.text) for h in hits)
        average = sum(len(c.text) for c in chunks) // len(chunks)
        score = f"{found}/{len(questions)}"
        print(f"{name:<15} {len(chunks):>6} {average:>9}  {score:>15}  {sent // len(questions):>10}")
        client.delete_collection(collection)
