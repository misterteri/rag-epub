"""One-shot local build: 8 EPUBs -> chunks (1024/200, same as evaluated config) ->
bge-small embeddings -> persisted SimpleVectorStore index (committed to the repo so
the Space never rebuilds on wake). Run from repo root:
    python space/build_index.py"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llama_index.core import Document, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.readers.file import EpubReader

from rag_pipeline import build_embed_model, strip_gutenberg_boilerplate

PERSIST_DIR = Path(__file__).resolve().parent / "index"


def main() -> None:
    raw = SimpleDirectoryReader(
        "./epub", filename_as_id=True, file_extractor={".epub": EpubReader()}
    ).load_data()
    docs = []
    for d in raw:
        # filename_as_id bakes the absolute source path into id_ and metadata['file_path'];
        # this index ships in the public Space/repo, so rewrite both to a repo-relative form
        # before persisting (an absolute path would leak the build machine's home dir/username).
        rel_path = f"epub/{Path(d.id_).name}"
        metadata = {**d.metadata, "file_path": rel_path}
        docs.append(Document(
            text=strip_gutenberg_boilerplate(d.text), metadata=metadata, id_=rel_path
        ))
    print(f"{len(docs)} books loaded")
    nodes = SimpleNodeParser.from_defaults(chunk_size=1024, chunk_overlap=200)\
        .get_nodes_from_documents(docs)
    print(f"{len(nodes)} chunks; embedding on CPU/GPU ...")
    index = VectorStoreIndex(nodes, embed_model=build_embed_model(), show_progress=True)
    index.storage_context.persist(persist_dir=str(PERSIST_DIR))
    size_mb = sum(f.stat().st_size for f in PERSIST_DIR.rglob("*")) / 1e6
    print(f"persisted -> {PERSIST_DIR} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
