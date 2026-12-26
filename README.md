# ticketlab

A support-ticket project for the Agentic AI course.

- **Week 2:** `main.py` sorts tickets into categories with Claude (needs `ANTHROPIC_API_KEY` in `.env`).
- **Week 3:** `labs/w3_*.py` finds the help article that answers a ticket. Runs on your laptop, no API key.
  Notes: https://notes.sankalpsaxena.live/agentic-ai/embeddings-and-search/

## Run Week 3

```bash
docker compose up -d                          # start Qdrant (dashboard: http://localhost:6333/dashboard)
uv sync
uv run python -m labs.w3_s6_ingest            # run this first: loads the help centre
```

| Lab | Shows | Needs Qdrant |
|---|---|---|
| `labs.w3_s1_meaning_as_numbers` | Similar meaning = similar numbers | No |
| `labs.w3_s2_compare_models` | Three embedding models on the same questions | Yes |
| `labs.w3_s2_hinglish` | A multilingual model on Hinglish | No |
| `labs.w3_s4_hnsw_vs_exact` | Exact search vs HNSW on 200,000 vectors | Yes |
| `labs.w3_s5_chunking` | Six chunking strategies compared | Yes |
| `labs.w3_s6_ingest` | Loads the help centre, first semantic search | Yes |
| `labs.w3_s7_filters` | When a filter helps and when it hurts | Yes, after ingest |
| `labs.w3_s8_evaluate` | Keyword vs dense vs hybrid | Yes, after ingest |
| `labs.w3_s9_find_help` | Articles + past tickets together | Yes, after ingest |

Tests: `uv run pytest`. The search tests are skipped unless Qdrant is running and
`w3_s6_ingest` and `w3_s9_find_help` have been run.

Stop Qdrant with `docker compose down`. Your data stays in `qdrant_storage/`.

## About the data

This is a rebuild from the public notes, not the instructor's original project. The code shown in
the notes is used closely, but the articles, past tickets and test questions in `data/` were
written for this rebuild, so scores differ from the notes.
