"""Section 2: does a "multilingual" model understand Hinglish? Doesn't need Qdrant."""
from ticketlab.embed import cosine, embed_query, embed_texts

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ENGLISH = ["charged twice", "photos not uploading"]
QUERIES = [
    "do baar paise kat gaye",            # Hinglish: Hindi in English letters
    "दो बार पैसे कट गए",                    # the same sentence in Devanagari
    "photo upload nahi ho raha",
    "फ़ोटो अपलोड नहीं हो रही",
]

if __name__ == "__main__":
    targets = embed_texts(ENGLISH, MODEL)
    print(" " * 35 + "similarity to:  " + "   ".join(f'"{e}"' for e in ENGLISH))
    for q in QUERIES:
        v = embed_query(q, MODEL)
        print(f"multilingual   {q:<38}" + "".join(f"{cosine(v, t):>7.2f}{'':<12}" for t in targets).rstrip())
