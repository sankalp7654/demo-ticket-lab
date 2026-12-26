"""Section 6: put the help centre into Qdrant, then run the first semantic search. Run this first."""
import time

from ticketlab.chunking import chunk_article
from ticketlab.kb import load_articles
from ticketlab.logging_setup import setup_logging
from ticketlab.search import search
from ticketlab.store import COLLECTION, create_collection, get_client, ingest

if __name__ == "__main__":
    setup_logging()
    client = get_client()
    create_collection(client, recreate=True)               # start clean, so chunks we no longer make disappear
    chunks = [c for a in load_articles() for c in chunk_article(a)]
    print(f"{len(chunks)} chunks from the help centre")

    started = time.perf_counter()
    count = ingest(client, chunks)
    print(f"ingested {count} points in {time.perf_counter() - started:.1f}s")

    info = client.get_collection(COLLECTION)
    print(f"status: {info.status.value} | vectors: {list(info.config.params.vectors)} "
          f"| sparse: {list(info.config.params.sparse_vectors)}")
    print("payload indexes:", sorted(info.payload_schema))

    query = "money deducted two times for one subscription"
    print(f'\n"{query}"   (dense)')
    for h in search(client, query, mode="dense", limit=3):
        print(f"  {h.score:.3f} {h.article_id} {h.title} > {h.section}")
