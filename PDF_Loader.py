
from langchain_community.document_loaders import PyMuPDFLoader
from pathlib import Path


# Step - 1 (PDF Loader)

def PDF_Loaders(file_path):

    pdf_file = Path(file_path)

    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_file}")

    if pdf_file.suffix.lower() != ".pdf":
        raise ValueError(f"Not a PDF file: {pdf_file}")

    loader = PyMuPDFLoader(str(pdf_file))

    documents = []

    for page in loader.load():

        content = page.page_content.strip()

        if not content:
            continue

        page.page_content = content

        page.metadata = {
            "book_name": page.metadata.get("title") or pdf_file.stem,
            "author": page.metadata.get("author") or "Unknown",
            "page_number": page.metadata.get("page", 0) + 1,
            "source": str(pdf_file)
        }

        documents.append(page)

    print(f"Loaded Pages: {len(documents)} from {pdf_file.name}")

    return documents
