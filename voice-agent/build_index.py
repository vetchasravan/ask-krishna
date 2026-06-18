import os

MD_PATH = "/Users/arvis/Downloads/Bhagavad-gita-As-It-Is.md"
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gita_index")
CHUNK_WORDS = 500
OVERLAP_WORDS = 60


def chunk_text(text: str) -> list[str]:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i : i + CHUNK_WORDS]))
        i += CHUNK_WORDS - OVERLAP_WORDS
    return chunks


def main() -> None:
    import chromadb
    from chromadb.utils import embedding_functions

    print(f"Reading {MD_PATH} …")
    with open(MD_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = chunk_text(text)
    print(f"Split into {len(chunks)} chunks ({CHUNK_WORDS} words, {OVERLAP_WORDS}-word overlap)")

    print("Building ChromaDB index…")
    client = chromadb.PersistentClient(path=DB_PATH)

    try:
        client.delete_collection("gita")
    except Exception:
        pass

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    collection = client.create_collection("gita", embedding_function=ef)

    batch = 100
    for i in range(0, len(chunks), batch):
        slice_ = chunks[i : i + batch]
        collection.add(
            documents=slice_,
            ids=[f"c{j}" for j in range(i, i + len(slice_))],
        )
        print(f"  {min(i + batch, len(chunks))}/{len(chunks)} chunks indexed", flush=True)

    print(f"\nDone — index saved to {DB_PATH}")


if __name__ == "__main__":
    main()
