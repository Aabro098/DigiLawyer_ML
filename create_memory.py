from pathlib import Path
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from local_embeddings import TfidfEmbeddings


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data"
DB_FAISS_PATH = BASE_DIR / "vectorstore" / "db_faiss"
VECTORIZER_PATH = DB_FAISS_PATH / "tfidf_vectorizer.joblib"


def load_pdf_files(data_path: Path):
    loader = DirectoryLoader(
        str(data_path),
        glob="**/*.pdf",
        show_progress=True,
        silent_errors=True,
        loader_cls=PyPDFLoader,
    )
    return loader.load()


def create_chunks(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return text_splitter.split_documents(extracted_data)


def build_vector_database():
    documents = load_pdf_files(DATA_PATH)
    if not documents:
        raise FileNotFoundError(f"No PDF files were found in {DATA_PATH}")

    print(f"Loaded {len(documents)} document pages.")
    text_chunks = create_chunks(documents)
    print(f"Created {len(text_chunks)} text chunks.")

    chunk_texts = [chunk.page_content for chunk in text_chunks]
    embedding_model = TfidfEmbeddings(VECTORIZER_PATH).fit(chunk_texts)
    db = FAISS.from_documents(text_chunks, embedding_model)

    DB_FAISS_PATH.parent.mkdir(parents=True, exist_ok=True)
    db.save_local(str(DB_FAISS_PATH))
    print(f"Saved FAISS vector database to {DB_FAISS_PATH}")


if __name__ == "__main__":
    build_vector_database()