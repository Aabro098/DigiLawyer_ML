from __future__ import annotations
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from langchain_community.vectorstores import FAISS

from local_embeddings import TfidfEmbeddings


BASE_DIR = Path(__file__).resolve().parent
DB_FAISS_PATH = BASE_DIR / "vectorstore" / "db_faiss"
VECTORIZER_PATH = DB_FAISS_PATH / "tfidf_vectorizer.joblib"


def load_vectorstore():
    if not DB_FAISS_PATH.exists():
        raise FileNotFoundError(
            f"Vector database not found at {DB_FAISS_PATH}. Run create_memory.py first."
        )

    embeddings = TfidfEmbeddings(VECTORIZER_PATH)
    return FAISS.load_local(
        str(DB_FAISS_PATH),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def retrieve_documents(vectorstore, question: str, k: int = 4):
    return vectorstore.similarity_search(question, k=k)


def answer_question(vectorstore, question: str):
    documents = retrieve_documents(vectorstore, question, k=1)

    if not documents:
        return "I could not find an answer in the provided documents."

    answer = documents[0].page_content.strip()
    return answer or "I could not find an answer in the provided documents."


def main():
    vectorstore = load_vectorstore()
    # print("Document chatbot is ready. Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()

        if not question:
            continue

        answer = answer_question(vectorstore, question)
        print(f"\nChatbot: {answer}\n")


if __name__ == "__main__":
    main()