"""Section 4: exact search vs HNSW on 200,000 fake vectors. Needs Qdrant (and about 1 GB of free disk)."""
import time

import numpy as np
from qdrant_client import models

from ticketlab.store import get_client

N, DIM, TOPICS, QUERIES, K = 200_000, 384, 500, 50, 10
NAME = "lab_hnsw"


def fake_embeddings(rng, centres, n: int) -> np.ndarray:
    """Points scattered around topics, like real embeddings (random noise has no neighbourhoods)."""
    v = centres[rng.integers(len(centres), size=n)] + rng.normal(scale=0.8, size=(n, DIM))
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def run(client, queries, params) -> tuple[list[set[int]], float]:
    found, started = [], time.perf_counter()
    for q in queries:
        res = client.query_points(NAME, query=q, limit=K, search_params=params, with_payload=False)
        found.append({p.id for p in res.points})
    return found, (time.perf_counter() - started) / len(queries) * 1000


if __name__ == "__main__":
    client = get_client()
    rng = np.random.default_rng(42)
    centres = rng.normal(size=(TOPICS, DIM))
    vectors = fake_embeddings(rng, centres, N)
    queries = fake_embeddings(rng, centres, QUERIES).tolist()

    if client.collection_exists(NAME):
        client.delete_collection(NAME)
    client.create_collection(NAME, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    try:
        started = time.perf_counter()
        client.upload_collection(NAME, vectors=vectors, ids=range(N), batch_size=1000, parallel=1, wait=True)
        time.sleep(2)                                       # give the optimizer a moment to start
        while True:                                         # it builds the HNSW graph in the background
            info = client.get_collection(NAME)
            if info.status == models.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) >= N * 0.9:
                break
            if time.perf_counter() - started > 600:
                raise SystemExit(f"index not ready after 10 minutes: {info.status}, {info.indexed_vectors_count} indexed")
            time.sleep(0.5)
        print(f"inserted + indexed {N:,} vectors in {time.perf_counter() - started:.1f}s")

        run(client, queries, None)                          # warm up, so the first measurement is fair
        truth, ms = run(client, queries, models.SearchParams(exact=True))
        print(f"exact (flat):  {ms:5.1f} ms/query   recall 1.000 (it IS the truth)")
        for ef in (10, 32, 128):
            found, ms = run(client, queries, models.SearchParams(hnsw_ef=ef))
            recall = np.mean([len(f & t) / K for f, t in zip(found, truth)])
            print(f"HNSW ef={ef:<4}   {ms:5.1f} ms/query   recall {recall:.3f}")
    finally:
        client.delete_collection(NAME)                      # 200,000 vectors: don't leave them on your disk
