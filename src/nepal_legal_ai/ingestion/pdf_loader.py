import re

import pymupdf


def clean_text(text):
    # every page has this website header, it is not useful
    text = text.replace("www.lawcommission.gov.np", "").strip()
    # remove the page number at the top of the page
    text = re.sub(r"^\d+\s+", "", text)
    # PDF breaks sentences into many lines, join them back
    text = text.replace("\n", " ")
    # "self -rule" -> "self-rule" and "multi- cultural" -> "multi-cultural"
    text = re.sub(r"\s+-(?=\w)", "-", text)
    text = re.sub(r"(?<=\w)-\s+(?=\w)", "-", text)
    # "carried out ," -> "carried out,"
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    # many spaces -> one space
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_pdf(path):
    """Read a PDF and return a list of pages with their clean text."""
    pages = []
    with pymupdf.open(path) as doc:
        for page_number, page in enumerate(doc, start=1):
            text = clean_text(page.get_text())
            pages.append({"page": page_number, "text": text})
    return pages
