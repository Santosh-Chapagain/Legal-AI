"""Tools the chatbot's LLM can call to find text in the Constitution of Nepal.

Three general tools, one for each way of reading the document:
    search_constitution(query, part)  - find passages by meaning
    get_section(kind, number)         - read one Article, Part or Schedule
    list_section(kind, start, end)    - list and count many Articles, Parts or Schedules
"""

import re

from langchain_core.tools import tool

from nepal_legal_ai.ingestion.chunker import find_parts, find_schedules, part_line, set_last_articles

MAX_SECTION_CHUNKS = 8  # a very long Article or Schedule is cut here so the prompt stays small
MAX_LIST_LINES = 60  # longer lists only give the count, all 308 titles do not fit in the prompt

# an Article heading with its title, e.g. "17. Right to Freedom:" or "242. Public Service Commission (1)"
ARTICLE_TITLE = re.compile(r"(?<![\w(-])(\d{1,3})\. ([A-Z][^:.]{2,120}?)(?::| \(1\))")


def chunk_number(chunk):
    """Position of a chunk in the document, e.g. "constitution_of_nepal-27" -> 27."""
    return int(chunk["id"].rsplit("-", 1)[1])


def find_article_titles(all_chunks):
    """Title of every Article read from its heading, e.g. {17: "Right to Freedom"}."""
    # join the chunks, a heading can be cut between two chunks ("51." | "Policies of the State:")
    text = " ".join(chunk["text"] for chunk in all_chunks if chunk["article"])

    titles = {}
    last = 0
    for match in ARTICLE_TITLE.finditer(text):
        number = int(match.group(1))
        # Articles go in order, so ignore numbers that jump back or too far ahead
        if last < number <= last + 5:
            titles[number] = match.group(2).strip()
            last = number
    return titles


def list_chunk(chunk_id, kind, lines, start, end, total):
    """A list of titles shaped like a chunk, so the generator can use it as a source."""
    name = kind.capitalize()
    # the counts are written out, a small model miscounts a long list on its own
    count = f"Total: {len(lines)} {name}s (from {name} {start} to {name} {end}). The Constitution has {total} {name}s in all."
    if len(lines) > MAX_LIST_LINES:
        return {"id": chunk_id, "text": count + " (The list of titles is too long to show.)", "article": "", "page": "several"}
    text = count + "\n" + "\n".join(lines) + "\n" + count
    article = f"{start} to {end}" if kind == "article" else ""
    return {"id": chunk_id, "text": text, "article": article, "page": "several"}


def make_tools(retriever, all_chunks):
    """Build the tools. They need the retriever and every chunk of the document."""
    # keep chunks in document order, so an Article is read from start to end
    all_chunks = sorted(all_chunks, key=chunk_number)
    text = " ".join(chunk["text"] for chunk in all_chunks)

    article_titles = find_article_titles(all_chunks)
    parts = set_last_articles(find_parts(text), max(article_titles))
    parts_by_number = {part["number"]: part for part in parts}

    # one line for every Article, Part and Schedule, e.g. lines["part"][3] = "Part 3: Fundamental Rights and Duties (Articles 16 to 48)"
    lines = {
        "article": {number: f"Article {number}: {title}" for number, title in article_titles.items()},
        "part": {part["number"]: part_line(part) for part in parts},
        "schedule": {s["number"]: f"Schedule {s['number']}: {s['title']}" for s in find_schedules(text)},
    }

    @tool
    def search_constitution(query: str, part: int | None = None) -> list:
        """Search the Constitution of Nepal for the passages most relevant to a question.
        Use this for questions that do not name an Article, Part or Schedule number.
        Give part only to search inside one Part, e.g. part=3 for "what does Part 3 say about education?"."""
        return retriever.retrieve(query, top_k=5, part=part)

    @tool
    def get_section(kind: str, number: int) -> list:
        """Get one Article, Part or Schedule of the Constitution of Nepal by its number.
        kind is "article", "part" or "schedule", e.g. kind="article", number=16 for "Article 16".
        An Article or Schedule comes as its full text, a Part as the list of its Articles."""
        kind = kind.lower().rstrip("s")  # "Articles" -> "article"
        if kind == "part":
            part = parts_by_number[number]
            numbers = range(part["first_article"], part["last_article"] + 1)
            article_lines = [lines["article"][n] for n in numbers if n in lines["article"]]
            chunk = list_chunk(f"part-{number}", "article", article_lines, numbers[0], numbers[-1], len(lines["article"]))
            chunk["text"] = part_line(part) + "\n" + chunk["text"]
            return [chunk]

        # chunk metadata lists the Articles or Schedules it contains, e.g. "20, 21, 22"
        chunks = [c for c in all_chunks if str(number) in c[kind].split(", ")]
        return chunks[:MAX_SECTION_CHUNKS]

    @tool
    def list_section(kind: str, start: int | None = None, end: int | None = None) -> list:
        """List the number and title of every Article, Part or Schedule from start to end, with the total count.
        kind is "article", "part" or "schedule", e.g. kind="article", start=16, end=46.
        Leave start and end out to list all of them. Use this to count, list or get an overview of many at once."""
        kind = kind.lower().rstrip("s")
        # no start or end means from the first or up to the last one
        start = start or 1
        end = end or max(lines[kind])
        found = [lines[kind][n] for n in range(start, end + 1) if n in lines[kind]]
        if not found:
            return []
        return [list_chunk(f"{kind}-list-{start}-{end}", kind, found, start, end, len(lines[kind]))]

    return [search_constitution, get_section, list_section]
