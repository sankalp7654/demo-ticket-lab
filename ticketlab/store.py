"""Everything that writes to Qdrant: create collections, turn chunks into points, upsert."""
import logging
import uuid

from qdrant_client import QdrantClient, models

from .chunking import Chunk
from .embed import dense_model, embed_texts, sparse_model
from .kb import PastTicket

log = logging.getLogger("ticketlab.store")

COLLECTION = "help_center"
TICKETS = "past_tickets"


def get_client(url: str = "http://localhost:6333") -> QdrantClient:
    return QdrantClient(url=url, timeout=30)


def create_collection(client: QdrantClient, name: str = COLLECTION, *, recreate: bool = False) -> None:
    if client.collection_exists(name):
        if not recreate:
            return
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config={
            "dense": models.VectorParams(size=384, distance=models.Distance.COSINE),   # must match the model
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),           # section 7
        },
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),                     # section 4's defaults
    )
    # Payload indexes make filters fast, like an index on a SQL column (section 7)
    for field, schema in [("area", models.PayloadSchemaType.KEYWORD),
                          ("article_id", models.PayloadSchemaType.KEYWORD),
                          ("platforms", models.PayloadSchemaType.KEYWORD),
                          ("plans", models.PayloadSchemaType.KEYWORD),
                          ("updated", models.PayloadSchemaType.DATETIME)]:
        client.create_payload_index(name, field_name=field, field_schema=schema)
    log.info("created collection %s", name)


def point_id(chunk_id: str) -> str:
    # Qdrant ids must be integers or UUIDs. uuid5 turns "B03#2" into the SAME uuid every
    # time, so re-running ingest overwrites points instead of creating duplicates.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"snapnest/{chunk_id}"))


def to_points(chunks: list[Chunk]) -> list[models.PointStruct]:
    texts = [c.text for c in chunks]
    dense = list(dense_model().passage_embed(texts))
    sparse = list(sparse_model().passage_embed(texts))
    return [
        models.PointStruct(
            id=point_id(c.id),
            vector={"dense": d.tolist(),
                    "bm25": models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())},
            payload={"chunk_id": c.id, "article_id": c.article_id, "title": c.title,
                     "section": c.section, "text": c.text, **c.meta},
        )
        for c, d, s in zip(chunks, dense, sparse)
    ]


def ingest(client: QdrantClient, chunks: list[Chunk], name: str = COLLECTION, batch: int = 64) -> int:
    for i in range(0, len(chunks), batch):                  # send in batches, not one giant request
        client.upsert(name, points=to_points(chunks[i:i + batch]), wait=True)
    count = client.count(name, exact=True).count
    log.info("collection %s now has %d points", name, count)
    return count


def ingest_tickets(client: QdrantClient, tickets: list[PastTicket], name: str = TICKETS) -> int:
    """Past tickets are a different shape of data, so they get their own collection."""
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name, vectors_config={"dense": models.VectorParams(size=384, distance=models.Distance.COSINE)})
    vectors = embed_texts([t.text for t in tickets])        # embed the customer's words, not the resolution
    client.upsert(name, wait=True, points=[
        models.PointStruct(id=t.id, vector={"dense": v.tolist()},
                           payload={"id": t.id, "text": t.text, "resolution": t.resolution, "articles": t.articles})
        for t, v in zip(tickets, vectors)
    ])
    count = client.count(name, exact=True).count
    log.info("collection %s now has %d points", name, count)
    return count
