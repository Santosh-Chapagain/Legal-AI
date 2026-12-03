from nepal_legal_ai.ingestion.chunker import (
    add_article_numbers,
    add_parts_and_schedules,
    chunk_pages,
    make_outline_chunk,
)
from nepal_legal_ai.ingestion.embedder import embed_texts, load_embedding_model
from nepal_legal_ai.ingestion.pdf_loader import load_pdf
from nepal_legal_ai.ingestion.vector_store import add_chunks, create_collection

PDF_PATH = "data/raw/law.pdf"
SOURCE_NAME = "constitution_of_nepal"
CHROMA_FOLDER = "indexes/chroma"
COLLECTION_NAME = "nepal_law"
EMBEDDING_MODEL = "BAAI/bge-m3"


def main():
    pages = load_pdf(PDF_PATH)
    print(f"Loaded {len(pages)} pages")

    chunks = add_article_numbers(chunk_pages(pages, SOURCE_NAME))
    chunks = add_parts_and_schedules(chunks)
    # added last, so the ids of the other chunks do not change
    chunks.append(make_outline_chunk(chunks, SOURCE_NAME))
    print(f"Created {len(chunks)} chunks")

    model = load_embedding_model(EMBEDDING_MODEL)
    vectors = embed_texts(model, [c["text"] for c in chunks])

    collection = create_collection(CHROMA_FOLDER, COLLECTION_NAME)
    add_chunks(collection, chunks, vectors)
    print(f"Saved {collection.count()} chunks to {CHROMA_FOLDER}")


if __name__ == "__main__":
    main()
