"""Section 2: three embedding models, same chunks, same 32 questions. Needs Qdrant."""
import time

from qdrant_client import models

from ticketlab.chunking import chunk_article
from ticketlab.embed import dense_model, embed_query, embed_texts
from ticketlab.evaluate import evaluate
from ticketlab.kb import load_articles, load_questions
from ticketlab.store import get_client

MODELS = [
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
]

if __name__ == "__main__":
    client = get_client()
    chunks = [c for a in load_articles() for c in chunk_article(a)]
    questions = load_questions()
    hinglish = [q for q in questions if q.kind == "hinglish"]

    for model in MODELS:
        dense_model(model)                                 # download/load first, so we time only the embedding
        started = time.perf_counter()
        vecs = embed_texts([c.text for c in chunks], model)
        took = time.perf_counter() - started

        # Vectors from different models live on different maps: one collection per model
        name = "lab_compare_models"
        if client.collection_exists(name):
            client.delete_collection(name)
        client.create_collection(name, vectors_config=models.VectorParams(
            size=vecs.shape[1], distance=models.Distance.COSINE))
        client.upsert(name, wait=True, points=[
            models.PointStruct(id=i, vector=v.tolist(), payload={"article_id": c.article_id})
            for i, (c, v) in enumerate(zip(chunks, vecs))])

        def retrieve(q: str) -> list[str]:
            res = client.query_points(name, query=embed_query(q, model).tolist(), limit=20)
            return list(dict.fromkeys(p.payload["article_id"] for p in res.points))

        everything, only_hinglish = evaluate("all", retrieve, questions), evaluate("hinglish", retrieve, hinglish)
        print(f"{model.split('/')[-1]:<38} dim={vecs.shape[1]}  embed {len(chunks)} chunks: {took:4.1f}s   "
              f"Hit@3 all={everything.hit_rate:.2f}  MRR={everything.mrr:.2f}   "
              f"Hinglish Hit@3={only_hinglish.hit_rate:.2f}")
        client.delete_collection(name)
