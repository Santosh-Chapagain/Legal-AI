"""Export every chunk stored in ChromaDB to a JSON file (used to write the golden dataset)."""

import json

from nepal_legal_ai.ingestion.vector_store import get_collection

CHROMA_FOLDER = "indexes/chroma"
COLLECTION_NAME = "nepal_law"
OUTPUT_FILE = "data/processed/all_chunks.json"


def main():
    collection = get_collection(CHROMA_FOLDER, COLLECTION_NAME)
    data = collection.get(include=["documents", "metadatas"])

    chunks = []
    for chunk_id, text, metadata in zip(data["ids"], data["documents"], data["metadatas"]):
        chunks.append({"id": chunk_id, "page": metadata["page"], "source": metadata["source"], "text": text})

    # same order as in the PDF (ids look like "constitution_of_nepal-12")
    chunks.sort(key=lambda c: int(c["id"].split("-")[-1]))

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"Exported {len(chunks)} chunks to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
