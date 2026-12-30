from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PDF_PATH = "/Users/aswino/Downloads/bns_2023.pdf"
DB_DIR = "./bns_chroma_db"
START_PAGE = 24  # 1-based PDF page number

print("Loading PDF...")
loader = PyMuPDFLoader(PDF_PATH)
all_docs = loader.load()

# Keep only from page 24 onwards (index 23+)
docs = all_docs[START_PAGE - 1:]

print(f"Loaded {len(docs)} pages (pages {START_PAGE}–{len(all_docs)}). Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
)
chunks = splitter.split_documents(docs)

print(f"Embedding {len(chunks)} chunks...")
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=DB_DIR,
)

print(f"Done! Vector DB saved to {DB_DIR}")