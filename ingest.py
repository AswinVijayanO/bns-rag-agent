import os

from dotenv import load_dotenv
from fastembed import TextEmbedding
import pymupdf
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PDF_PATH = os.getenv("BNS_PDF_PATH", "./bns_2023.pdf")
DB_DIR = os.getenv("BNS_DB_DIR", "./bns_chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
START_PAGE = 24  # 1-based PDF page number


class FastEmbedWrapper(Embeddings):
    """Lightweight ONNX-based embeddings compatible with bge-small-en-v1.5."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(self.model.embed([text])).tolist()


def get_embeddings() -> Embeddings:
    return FastEmbedWrapper(model_name=EMBEDDING_MODEL)


def build_vectorstore(
    pdf_path: str = PDF_PATH,
    db_dir: str = DB_DIR,
    embeddings: Embeddings | None = None,
) -> Chroma:
    """Load BNS PDF from page 24 onwards, chunk it, and store in Chroma."""
    if embeddings is None:
        embeddings = get_embeddings()

    pdf = pymupdf.open(pdf_path)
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
