from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_pages(pages, source, chunk_size=1000, chunk_overlap=150):
    """Split each page into smaller chunks and keep the page number with each chunk."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for page in pages:
        for text in splitter.split_text(page["text"]):
            chunks.append(
                {
                    "id": f"{source}-{len(chunks)}",
                    "text": text,
                    "source": source,
                    "page": page["page"],
                }
            )
    return chunks
