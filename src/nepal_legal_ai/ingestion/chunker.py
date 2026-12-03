import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

# an Article heading looks like "100. Vote of Confidence ..." (number, dot, capital letter)
ARTICLE_HEADING = re.compile(r"(?<![\w(-])(\d{1,3})\.(?= [A-Z]|$)")


def chunk_pages(pages, source, chunk_size=1000, chunk_overlap=150):
    """Split each page into smaller chunks and keep the page number with each chunk."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # try to cut at sentence end first, then ";" and ",", and at a space at worst (never inside a word)
        separators=[". ", "; ", ", ", " "],
        # keep the "." at the end of the sentence, not at the start of the next chunk
        keep_separator="end",
    )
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


def add_article_numbers(chunks):
    """Tag each chunk with the Article(s) it belongs to, e.g. "100" or "100, 101"."""
    current = 0
    started = False
    for chunk in chunks:
        # skip the cover page and preamble, Articles start at "Part-1"
        if "Part-1 " in chunk["text"]:
            started = True
        if not started:
            chunk["article"] = ""
            continue

        # a chunk without a heading still belongs to the last Article seen
        articles = [current] if current else []
        for match in ARTICLE_HEADING.finditer(chunk["text"]):
            number = int(match.group(1))
            # Articles go in order, so ignore numbers that jump back or too far ahead
            if current < number <= current + 5:
                if match.start() == 0:
                    articles = []
                articles.append(number)
                current = number
        chunk["article"] = ", ".join(str(n) for n in articles)
    return chunks
