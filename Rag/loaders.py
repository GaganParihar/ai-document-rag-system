from pathlib import Path
from pypdf import PdfReader
from docx import Document


def load_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return [{"text": file.read(), "source": str(file_path)}]


def load_pdf(file_path):
    reader = PdfReader(file_path)
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            documents.append({
                "text": text,
                "source": str(file_path),
                "page": page_number
            })

    return documents


def load_docx(file_path):
    doc = Document(file_path)
    text = "\n".join(
        paragraph.text
        for paragraph in doc.paragraphs
        if paragraph.text.strip()
    )

    return [{"text": text, "source": str(file_path)}]


def load_document(file_path):
    file_path = Path(file_path)
    extension = file_path.suffix.lower()

    if extension == ".txt":
        return load_txt(file_path)

    elif extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".docx":
        return load_docx(file_path)

    else:
        raise ValueError("Unsupported file format")
