import os

from dotenv import load_dotenv
import fitz
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PDF_PATH = os.getenv("BNS_PDF_PATH", "./bns_2023.pdf")
DB_DIR = os.getenv("BNS_DB_DIR", "./bns_chroma_db")
START_PAGE = 24  # 1-based PDF page number


def get_embeddings() -> OpenAIEmbeddings:
    base_url = os.getenv("EMBEDDING_BASE_URL") or os.getenv(
        "LLM_BASE_URL", "http://127.0.0.1:1235/v1"
    )
    api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("LLM_API_KEY", "lm-studio")
    model = os.getenv("EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5")
    return OpenAIEmbeddings(
        base_url=base_url,
        api_key=api_key,
        model=model,
        check_embedding_ctx_length=False,
    )


def build_vectorstore(
    pdf_path: str = PDF_PATH,
    db_dir: str = DB_DIR,
    embeddings: OpenAIEmbeddings | None = None,
) -> Chroma:
    """Load BNS PDF from page 24 onwards, chunk it, and store in Chroma."""
    if embeddings is None:
        embeddings = get_embeddings()

    pdf = fitz.open(pdf_path)
    docs = [
        Document(
            page_content=pdf[i].get_text(),
            metadata={"page": i, "source": pdf_path},
        )
        for i in range(START_PAGE - 1, len(pdf))
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    vectorstore = Chroma(persist_directory=db_dir, embedding_function=embeddings)
    batch_size = 50
    for i in range(0, len(chunks), batch_size):
        vectorstore.add_documents(chunks[i : i + batch_size])
    return vectorstore


if __name__ == "__main__":
    print(f"Building vector DB from {PDF_PATH} (page {START_PAGE}+) into {DB_DIR}...")
    vs = build_vectorstore()
    print(f"Done! Stored {vs._collection.count()} chunks in {DB_DIR}")
