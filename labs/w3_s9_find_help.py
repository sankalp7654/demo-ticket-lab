"""Section 9: search articles AND past tickets. Run w3_s6_ingest first."""
from ticketlab.evaluate import evaluate
from ticketlab.kb import load_past_tickets, load_questions
from ticketlab.search import find_help, search_articles, similar_tickets
from ticketlab.store import get_client, ingest_tickets

if __name__ == "__main__":
    client = get_client()
    print(f"{ingest_tickets(client, load_past_tickets())} past tickets loaded")

    print("\nWhy we need a threshold: nearest isn't always near")
    for q in ("do baar paise kat gaye", "photo upload nahi ho raha", "what's the weather"):
        print(f'"{q}"')
        for t in similar_tickets(client, q, limit=2, min_score=0.0):
            print(f"   {t.score:.3f} #{t.id} {t.articles} {t.text[:50]}")

    questions = load_questions()
    print()
    print(evaluate("hybrid", lambda q: search_articles(client, q), questions))
    best = evaluate("find_help", lambda q: find_help(client, q).articles, questions)
    print(best)
    print("still missed:", [q for q, _, _ in best.misses] or "none")

    for ticket in ("do baar paise kat gaye", "my CR3 photos are skipped", "SN-2210 again!!"):
        print(f"\n🎫 {ticket}")
        result = find_help(client, ticket)
        for t in result.similar:
            print(f"   seen before ({t.score:.2f}): #{t.id} → {t.resolution}")
        for h in result.chunks:
            print(f"   📄 {h.article_id} {h.title} > {h.section}")
