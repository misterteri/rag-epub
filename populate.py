import glob
import os
import weaviate
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.core import Document, SimpleDirectoryReader
from llama_index.readers.file import EpubReader
from llama_index.vector_stores.weaviate import WeaviateVectorStore

from rag_pipeline import (
    build_embed_model,
    load_epub_chapters,
    prepend_context_headers,
    strip_gutenberg_boilerplate,
)


def read_int_env(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


CHUNK_SIZE = read_int_env("RAG_CHUNK_SIZE", 1024)
CHUNK_OVERLAP = read_int_env("RAG_CHUNK_OVERLAP", 200)
CHAPTER_AWARE = os.getenv("RAG_CHAPTER_AWARE", "false").lower() == "true"
EMBED_METADATA = os.getenv("RAG_EMBED_METADATA", "false").lower() == "true"


def list_epub_paths():
    return sorted(glob.glob("./epub/*.epub"))


def build_documents():
    if CHAPTER_AWARE:
        docs = []
        for path in list_epub_paths():
            docs.extend(load_epub_chapters(path))
        return docs
    # legacy path: EpubReader (one Document per book) + boilerplate strip
    epubs = SimpleDirectoryReader(
        "./epub", filename_as_id=True, file_extractor={".epub": EpubReader()}
    ).load_data()
    return [
        Document(text=strip_gutenberg_boilerplate(d.text), metadata=d.metadata, id_=d.id_)
        for d in epubs
    ]


def main():
    # Initialize Weaviate client
    weaviate_client = weaviate.connect_to_local(
        port= 8080,
        grpc_port= 50051,
        )

    # Load epub documents (chapter-aware or legacy path, driven by CHAPTER_AWARE flag)
    epubs = build_documents()

    # Parse documents into nodes
    parser = SimpleNodeParser.from_defaults(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    nodes = parser.get_nodes_from_documents(epubs)

    if CHAPTER_AWARE and EMBED_METADATA:
        prepend_context_headers(nodes)

    # Embed with the SAME model the query path uses (rag_pipeline, RAG_EMBED_MODEL-driven),
    # so stored vectors match query vectors. Set RAG_EMBED_MODEL to re-ingest under a new
    # embedder; get_device() picks GPU when available.
    embed_model = build_embed_model()

    # Generate embeddings for nodes
    for node in nodes:
        node.embedding = embed_model.get_text_embedding(node.get_content())


    try:
        weaviate_vector_store = WeaviateVectorStore(
            weaviate_client=weaviate_client,
            index_name="Epub",
            text_key="content"
        )
        weaviate_vector_store.add(nodes)

        from collections import Counter
        by_book = Counter(n.metadata.get("book_title", n.metadata.get("file_name", "?")) for n in nodes)
        print("=== ingest sanity ===")
        for book, count in by_book.items():
            print(f"  {book}: {count} chunks")
        print(f"  TOTAL: {len(nodes)} chunks")

    finally:
        weaviate_client.close()

    print("Done populating Weaviate with epubs")


if __name__ == "__main__":
    main()
