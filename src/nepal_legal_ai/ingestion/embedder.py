from sentence_transformers import SentenceTransformer


def load_embedding_model(model_name="BAAI/bge-m3"):
    return SentenceTransformer(model_name)


def embed_texts(model, texts):
    # normalized vectors, so dot product = cosine similarity
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    return vectors.astype("float32")
