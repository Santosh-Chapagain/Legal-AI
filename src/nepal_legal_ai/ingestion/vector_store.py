import chromadb


def create_collection(folder, name):
    """Create a Chroma collection."""
    client = chromadb.PersistentClient(path=folder)
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    # we give our own normalized vectors, so use cosine distance
    return client.create_collection(name=name, configuration={"hnsw": {"space": "cosine"}})


def get_collection(folder, name):
    client = chromadb.PersistentClient(path=folder)
    return client.get_collection(name)


def add_chunks(collection, chunks, vectors):
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=vectors.tolist(),
        metadatas=[
            {"source": c["source"], "page": c["page"], "article": c["article"], "part": c["part"], "schedule": c["schedule"]}
            for c in chunks
        ],
    )
