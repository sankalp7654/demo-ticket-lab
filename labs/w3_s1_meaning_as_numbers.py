"""Section 1: similar meaning = similar numbers. Doesn't need Qdrant."""
from ticketlab.embed import cosine, embed_texts

tickets = [
    "I was charged twice this month.",
    "Money got deducted two times for one subscription",
    "My card shows a double payment to Snapnest",
    "App crashes when I upload a photo.",
    "The app closes by itself during backup",
    "Do you have an office in Pune?",
]

if __name__ == "__main__":
    vecs = embed_texts(tickets)
    print("shape:", vecs.shape)
    print("first 5 numbers of ticket 0:", vecs[0][:5].round(3))
    print("length of each vector:", (vecs ** 2).sum(axis=1).round(3))
    print(f"\nsimilarity to ticket 0: {tickets[0]!r}")
    for t, v in zip(tickets, vecs):
        print(f"  {cosine(vecs[0], v):.3f}  {t}")

    # Dot product cares about length, cosine only about direction
    x, y, z = [1, 2], [2, 4], [2, 1]
    dot = lambda a, b: float(sum(i * j for i, j in zip(a, b)))
    length = lambda a: dot(a, a) ** 0.5
    print(f"\ndot(x, y) = {dot(x, y)}     dot(x, z) = {dot(x, z)}")
    print(f"cos(x, y) = {dot(x, y) / length(x) / length(y):.1f}      cos(x, z) = {dot(x, z) / length(x) / length(z):.1f}")
