"""Section 7: a filter can fix a search, or remove the only right answer. Run w3_s6_ingest first."""
from ticketlab.search import make_filter, search
from ticketlab.store import get_client

CASES = [
    ("how do I cancel", {}),
    ("how do I cancel", {"area": "billing"}),
    ("download invoice", {}),
    ("download invoice", {"platform": "ios"}),             # the invoices article is tagged platforms: web
]

if __name__ == "__main__":
    client = get_client()
    for query, rules in CASES:
        label = " ".join(f"{k}={v}" for k, v in rules.items()) or "(no filter)"
        print(f"\n{query!r}  {label}")
        for h in search(client, query, mode="hybrid", limit=3, query_filter=make_filter(**rules)):
            print(f"   {h.score:.3f}  {h.article_id} {h.title} > {h.section}")
