
from pathlib import Path
from langchain_chroma import Chroma

from PDF_Loader import PDF_Loaders
from Chunks import Text_Splitter


# Initialize Vector Database

def Vector_DB(embedding_model):

    vector_store = Chroma(
        collection_name="personal_books",
        embedding_function=embedding_model,
        persist_directory="./chroma_db"
    )

    return vector_store


# Add Only New PDFs

def Add_Chunks(vector_store, folder_path="./Books", batch_size=100):

    folder = Path(folder_path)

    # Check folder existence

    if not folder.exists():
        print(f"Folder does not exist: {folder}")
        return vector_store

    # Get all PDF files

    pdf_files = list(folder.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found!")
        return vector_store

    print(f"Total PDFs Found: {len(pdf_files)}")

    # Get existing metadata

    data = vector_store.get(include=["metadatas"])

    existing_pdfs = {
        Path(meta["source"]).name
        for meta in (data.get("metadatas") or [])
        if meta and meta.get("source")
    }

    # Process PDFs

    for pdf_file in pdf_files:

        if pdf_file.name in existing_pdfs:
            print(f"Already Indexed: {pdf_file.name}")
            continue

        print(f"\nProcessing: {pdf_file.name}")

        try:

            # Load PDF

            documents = PDF_Loaders(pdf_file)

            if not documents:
                print(f"No pages loaded: {pdf_file.name}")
                continue

            print(f"Total Pages: {len(documents)}")

            # Split into chunks

            chunks = Text_Splitter(documents)

            if not chunks:
                print(f"No text found: {pdf_file.name}")
                continue

            print(f"Total Chunks: {len(chunks)}")

            # Store chunks in batches

            for i in range(0, len(chunks), batch_size):

                batch = chunks[i:i + batch_size]

                vector_store.add_documents(documents=batch)

                print(
                    f"Stored: {min(i + batch_size, len(chunks))}/{len(chunks)}"
                )

            existing_pdfs.add(pdf_file.name)

            print(f"Successfully Indexed: {pdf_file.name}")
            print("=" * 60)

        except Exception as e:

            print(f"Error processing {pdf_file.name}: {e}")

    return vector_store
