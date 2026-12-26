"""Section 8: keyword vs dense vs hybrid on 32 questions with known answers. Run w3_s6_ingest first."""
from ticketlab.evaluate import evaluate
from ticketlab.kb import load_questions
from ticketlab.search import search_articles
from ticketlab.store import get_client

if __name__ == "__main__":
    client = get_client()
    questions = load_questions()
    print(f"{len(questions)} questions with known answers\n")
    results = [evaluate(mode, lambda q: search_articles(client, q, mode=mode), questions)
               for mode in ("keyword", "dense", "hybrid")]
    for r in results:
        print(r)
    for r in results:                                      # the averages say "how good", the misses say "what's broken"
        print(f"\n{r.name} missed {len(r.misses)}:")
        for q, got, wanted in r.misses:
            print(f"   {q!r} → got {got}, wanted {wanted}")
