from pypdf import PdfReader


def load_pdf(path):
    """Read a PDF and return a list of pages with their text."""
    reader = PdfReader(path)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # every page has this website header, it is not useful
        text = text.replace("www.lawcommission.gov.np", "").strip()
        pages.append({"page": page_number, "text": text})
    return pages
