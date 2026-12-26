"""Construction de l'index : extraction, découpage, embeddings, ChromaDB."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import ingest, vectorstore  # noqa: E402
from src.chunking import chunk_pages  # noqa: E402
from src.config import CATALOGUE_DIR, CHROMA_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Construit la base vectorielle ChromaDB")
    parser.add_argument("--rebuild", action="store_true", help="supprime l'index existant")
    args = parser.parse_args()

    if not any(CATALOGUE_DIR.glob("*.pdf")):
        raise SystemExit(f"Aucun PDF dans {CATALOGUE_DIR}")

    start = time.time()
    print("1/4 Extraction des PDF (PyMuPDF, tableaux en Markdown)")
    pages = ingest.run()

    print("2/4 Découpage et métadonnées")
    chunks = chunk_pages(pages)
    print(f"    {len(chunks)} segments")

    if args.rebuild:
        print("3/4 Suppression de l'ancien index")
        vectorstore.reset()
    else:
        print("3/4 Ouverture de la collection")

    collection = vectorstore.get_collection()
    print("4/4 Embeddings et écriture dans ChromaDB")
    batch = 32
    for start_index in range(0, len(chunks), batch):
        block = chunks[start_index : start_index + batch]
        collection.add(
            ids=[c["id"] for c in block],
            documents=[c["text"] for c in block],
            metadatas=[
                {
                    "operator": c["operator"],
                    "operator_label": c["operator_label"],
                    "service_type": c["service_type"],
                    "segment": c["segment"],
                    "section": c["section"] or "",
                    "source_document": c["source_document"],
                    "page": c["page"],
                }
                for c in block
            ],
        )
        print(f"    {min(start_index + batch, len(chunks))}/{len(chunks)}", end="\r")
    print()
    print(f"Index prêt : {collection.count()} segments dans {CHROMA_DIR} "
          f"({time.time() - start:.1f} s)")


if __name__ == "__main__":
    main()
