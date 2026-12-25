from pypdf import PdfReader
from docx import Document

def load_txt(file_path):
    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:text = file.read()

    return text

# Load PDF files
def load_pdf(file_path):
    reader = PdfReader(file_path)
    pages = []
    for page_number, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({
            "text": text,
            "page": page_number + 1
        })

    return pages

# Load DOCX files
def load_docx(file_path):
    document = Document(file_path)
    paragraphs = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            paragraphs.append(text)

    return "\n\n".join(paragraphs)