"""Chroma vector store: data/processed ke txt files -> chunks -> Ollama embeddings.

Index banane ke liye:   python -m app.vector_store
Dobara se banane ke liye: python -m app.vector_store --rebuild
"""
import argparse
import hashlib
import re
from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.clients import app_params, embedder, logger

ROOT_DIR = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT_DIR / "data" / "processed"
PERSIST_DIR = ROOT_DIR / "saved-embeddings"


def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=app_params.collection_name,
        embedding_function=embedder,
        persist_directory=PERSIST_DIR.as_posix(),
    )


# shared objects jo API routers import karte hain
# (Chroma object banane se sirf connection khulta hai, embedding nahi hoti)
PROCESSED_TRANSCRIPTS_DIR = DOCS_DIR
chunk_size = app_params.chunk_size
chunk_overlap = app_params.chunk_overlap

vs = get_vector_store()


def load_chunks():
    if not DOCS_DIR.is_dir() or not any(DOCS_DIR.glob("*.txt")):
        raise FileNotFoundError(
            f"{DOCS_DIR} me koi .txt file nahi. Pehle `python main.py` chalayein."
        )

    loader = DirectoryLoader(
        path=DOCS_DIR.as_posix(),
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs = loader.load()

    chunker = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=app_params.tokenizer_encoding,
        chunk_size=app_params.chunk_size,
        chunk_overlap=app_params.chunk_overlap,
    )
    return chunker.split_documents(docs)


def build_index(rebuild: bool = False) -> Chroma:
    vs = get_vector_store()

    if rebuild:
        vs.delete_collection()
        vs = get_vector_store()

    if vs._collection.count() > 0:
        print(f"[vector_store] '{app_params.collection_name}' me pehle se "
              f"{vs._collection.count()} chunks hain, skip. (--rebuild se dobara banayein)")
        return vs

    chunks = load_chunks()
    print(f"[vector_store] {len(chunks)} chunks embed ho rahe hain "
          f"({app_params.embedding_model})...")
    vs.add_documents(chunks)
    print(f"[vector_store] done -> {PERSIST_DIR}")
    return vs


def chunk_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


# load and update knowledge base (sirf admin API /transcripts/sync se call hota hai)
def upsert_documents(chunk_size: int, chunk_overlap: int) -> dict:
    chunker = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=app_params.tokenizer_encoding,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    files = sorted(PROCESSED_TRANSCRIPTS_DIR.glob("*.txt"))
    skipped_files: list[str] = []
    to_embed_chunks: list[Document] = []
    to_embed_ids: list[str] = []

    for file_path in files:
        try:
            text = file_path.read_text(encoding="utf-8")
        except OSError as e:
            logger.warning(f"Could not read {file_path.name}: {e}")
            skipped_files.append(file_path.name)
            continue

        doc = Document(page_content=text, metadata={"source": file_path.name})
        file_chunks = chunker.split_documents([doc])

        if not file_chunks:
            skipped_files.append(file_path.name)
            continue

        candidate_ids = [f"{file_path.name}::{i}" for i in range(len(file_chunks))]
        existing = vs.get(ids=candidate_ids, include=["metadatas"])
        existing_hash_by_id = {
            id_: (meta or {}).get("chunk_hash")
            for id_, meta in zip(existing["ids"], existing["metadatas"])
        }

        for chunk_id, chunk in zip(candidate_ids, file_chunks):
            new_hash = chunk_hash(chunk.page_content)
            if existing_hash_by_id.get(chunk_id) == new_hash:
                continue
            chunk.metadata["chunk_hash"] = new_hash
            to_embed_chunks.append(chunk)
            to_embed_ids.append(chunk_id)

    if to_embed_chunks:
        vs.add_documents(to_embed_chunks, ids=to_embed_ids)

    logger.info(
        f"Transcript upsert: scanned {len(files)} files, "
        f"embedded {len(to_embed_chunks)} new/changed chunks, "
        f"{len(skipped_files)} files unreadable/empty"
    )

    return {
        "files_scanned": len(files),
        "files_ingested": len(files) - len(skipped_files),
        "chunks_added": len(to_embed_chunks),
        "skipped_files": skipped_files,
    }


@lru_cache(maxsize=1)
def get_retriever():
    vs = build_index(rebuild=False)  # khali ho to khud index bana deta hai

    dense = vs.as_retriever(
        search_type=app_params.search_type,
        search_kwargs={"k": app_params.k},
    )

    # hybrid: BM25 (exact words like "MAI", "4GB", "50MB") + dense (meaning)
    from langchain_classic.retrievers import EnsembleRetriever
    from langchain_community.retrievers import BM25Retriever

    bm25 = BM25Retriever.from_documents(
        load_chunks(),
        preprocess_func=lambda t: re.findall(r"\w+", t.lower()),
        k=app_params.k,
    )
    retriever = EnsembleRetriever(retrievers=[bm25, dense], weights=[0.5, 0.5])

    if app_params.contextual_compression:
        from langchain_classic.retrievers import ContextualCompressionRetriever
        from langchain_classic.retrievers.document_compressors import LLMChainExtractor
        from langchain_ollama import ChatOllama

        compressor = LLMChainExtractor.from_llm(
            ChatOllama(
                model=app_params.compression_llm or app_params.llm,
                temperature=0,
                reasoning=False,
            )
        )
        retriever = ContextualCompressionRetriever(
            base_compressor=compressor, base_retriever=retriever
        )

    # hybrid can return up to 2*k chunks; keep the top k (less noise in context)
    from langchain_core.runnables import RunnableLambda

    return retriever | RunnableLambda(lambda docs: docs[: app_params.k])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    build_index(rebuild=args.rebuild)
