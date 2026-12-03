import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

# an Article heading looks like "100. Vote of Confidence ..." (number, dot, capital letter)
ARTICLE_HEADING = re.compile(r"(?<![\w(-])(\d{1,3})\.(?= [A-Z]|$)")

# a Part heading with its title and first Article, e.g. "Part-3 Fundamental Rights and Duties 16. "
PART_HEADING = re.compile(r"Part-(\d+) ([A-Z][^.\d]*?) (\d{1,3})\. ")

# start of a Schedule, e.g. "Schedule-1 (Relating to clause (2) of Article 8)"
SCHEDULE_START = re.compile(r"Schedule-(\d+) \(Relating")

# a Schedule heading with its title, e.g. "Schedule-1 (Relating to clause (2) of Article 8) National Flag of Nepal"
# the title has no end mark, so it ends at "of Nepal", at "Provinces" or before "S.N." (start of the table)
SCHEDULE_HEADING = re.compile(
    r"Schedule-(\d+) \(Relating to (?:[^()]|\([^()]*\))*\) (.+?(?: of Nepal| Provinces(?= Province)|(?= S\.N\.)))"
)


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


def find_parts(text):
    """Every Part with its title and first Article, e.g. {"number": 3, "title": "Fundamental Rights and Duties", "first_article": 16}."""
    parts = []
    for match in PART_HEADING.finditer(text):
        number = int(match.group(1))
        # Parts go in order, this skips mentions like "Part-3 may be suspended" and repeats from chunk overlap
        if number == len(parts) + 1:
            parts.append({"number": number, "title": match.group(2).strip(), "first_article": int(match.group(3))})
    return parts


def find_schedules(text):
    """Every Schedule with its title, e.g. {"number": 1, "title": "National Flag of Nepal"}."""
    schedules = []
    for match in SCHEDULE_HEADING.finditer(text):
        number = int(match.group(1))
        if number == len(schedules) + 1:
            schedules.append({"number": number, "title": match.group(2).strip()})
    return schedules


def set_last_articles(parts, last_article):
    """Add the last Article of each Part, a Part ends where the next one starts."""
    for i, part in enumerate(parts):
        part["last_article"] = parts[i + 1]["first_article"] - 1 if i + 1 < len(parts) else last_article
    return parts


def part_line(part):
    """One line about a Part, e.g. "Part 3: Fundamental Rights and Duties (Articles 16 to 48)"."""
    first, last = part["first_article"], part["last_article"]
    articles = f"Article {first}" if first == last else f"Articles {first} to {last}"
    return f"Part {part['number']}: {part['title']} ({articles})"


def part_of(article, parts):
    """Part number of an Article, e.g. Article 17 -> Part 3."""
    number = 0
    for part in parts:
        if part["first_article"] <= article:
            number = part["number"]
    return number


def add_parts_and_schedules(chunks):
    """Tag each chunk with its Part(s) and Schedule(s), e.g. part "3" or schedule "5, 6"."""
    parts = find_parts(" ".join(chunk["text"] for chunk in chunks))
    current = 0
    for chunk in chunks:
        # Schedules come after the last Article, a chunk without a heading belongs to the last Schedule seen
        starts_in_schedule = current > 0
        schedules = [current] if current else []
        for match in SCHEDULE_START.finditer(chunk["text"]):
            number = int(match.group(1))
            if number == current + 1:
                if match.start() == 0:
                    schedules = []
                    starts_in_schedule = True
                schedules.append(number)
                current = number
        if starts_in_schedule:
            chunk["article"] = ""  # Schedule text is not part of Article 308
        chunk["schedule"] = ", ".join(str(n) for n in schedules)

        # the Part comes from the Articles in the chunk
        chunk_parts = []
        for article in chunk["article"].split(", "):
            if article and part_of(int(article), parts) not in chunk_parts:
                chunk_parts.append(part_of(int(article), parts))
        chunk["part"] = ", ".join(str(n) for n in chunk_parts)
    return chunks


def make_outline_chunk(chunks, source):
    """One extra chunk with the layout of the whole Constitution, for questions like "how many Parts are there?"."""
    text = " ".join(chunk["text"] for chunk in chunks)
    last_article = max(int(n) for chunk in chunks for n in chunk["article"].split(", ") if n)
    parts = set_last_articles(find_parts(text), last_article)
    schedules = find_schedules(text)

    lines = [
        f"Structure of the Constitution of Nepal: it has {len(parts)} Parts, "
        f"{last_article} Articles and {len(schedules)} Schedules.",
        "",
        "Parts:",
    ]
    lines += [part_line(part) for part in parts]
    lines += ["", "Schedules:"]
    lines += [f"Schedule {s['number']}: {s['title']}" for s in schedules]

    # next id in order, so it works like any other chunk
    return {
        "id": f"{source}-{len(chunks)}",
        "text": "\n".join(lines),
        "source": source,
        "page": "all",
        "article": "",
        "part": "",
        "schedule": "",
    }
