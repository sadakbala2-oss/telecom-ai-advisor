"""Étape 1 (suite) : découpage en segments et construction des métadonnées.

Chaque segment porte : l'opérateur, le type de service, le segment de clientèle,
le document source, la page et l'intitulé de section. Ces métadonnées servent
ensuite au filtrage dans ChromaDB (comparer les trois opérateurs, filtrer par
budget, restreindre à un type de service).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CHUNK_OVERLAP, CHUNK_SIZE, OPERATOR_LABELS, PAGES_DIR

# Règles de classement du type de service, appliquées aux intitulés de section
# puis, à défaut, au texte du segment.
SERVICE_RULES: list[tuple[str, str]] = [
    (r"\broaming\b", "mobile"),
    (r"\bmobile\b|\bforfait|\billimit|\bpass\b|\bsms\b|\brecharge|\bpr[ée]pay|\btic tac|\b5g\b|\b4g\b|\bgo\b", "mobile"),
    (r"\bfibre\b|\badsl\b|\binternet\b|\bbox\b|\bliaison|\bvsat\b|\bvpn\b|\bd[ée]bit", "internet"),
    (r"\bfixe\b|\bposte\b|\bt[ée]l[ée]phonie", "fixe"),
    (r"\bcloud\b|\bdatacenter|\bh[ée]bergement|\bmicrosoft 365|\bgoogle workspace|\bs[ée]curit|\bvisioconf|\bdigital", "services"),
]

SEGMENT_BY_OPERATOR = {
    "inwi": "grand_public",
    "orange": "entreprise",
    "maroc_telecom": "entreprise",
}


def classify(text: str) -> str:
    low = text.lower()
    for pattern, service in SERVICE_RULES:
        if re.search(pattern, low):
            return service
    return "autre"


def _looks_like_heading(line: str) -> bool:
    stripped = line.strip()
    if not (3 <= len(stripped) <= 70):
        return False
    if stripped.endswith((".", ";", ":")) and len(stripped.split()) > 8:
        return False
    letters = [c for c in stripped if c.isalpha()]
    if not letters:
        return False
    upper = sum(1 for c in letters if c.isupper()) / len(letters)
    return upper > 0.6 or re.match(r"^\d+(\.\d+)*[\.\)]?\s+[A-ZÉÀ]", stripped) is not None


def splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "| ", ". ", " ", ""],
        keep_separator=True,
    )


# Operateurs dont les pages sont des brochures graphiques : un bloc de texte
# y correspond a une offre, on ne melange donc pas plusieurs offres par segment.
BLOCK_PER_OFFER = {"orange"}


def chunk_blocks(page: dict) -> list[dict]:
    """Un segment par bloc de texte, avec son propre type de service."""
    label = OPERATOR_LABELS[page["operator"]]
    chunks = []
    for index, block in enumerate(page["blocks"]):
        text = block.strip()
        if len(text) < 40:
            continue
        first_line = text.split("\n", 1)[0].strip()
        section = first_line if len(first_line) <= 70 else ""
        service = classify(text)
        header = f"[{label} | {section or service} | p.{page['page']}]\n"
        chunks.append(
            {
                "id": f"{page['operator']}-p{page['page']}-b{index}",
                "text": header + text,
                "operator": page["operator"],
                "operator_label": label,
                "service_type": service,
                "segment": SEGMENT_BY_OPERATOR[page["operator"]],
                "section": section,
                "source_document": page["source_document"],
                "page": page["page"],
            }
        )
    return chunks


def chunk_pages(pages: list[dict]) -> list[dict]:
    split = splitter()
    chunks: list[dict] = []
    for page in pages:
        if page["operator"] in BLOCK_PER_OFFER and page.get("blocks"):
            chunks.extend(chunk_blocks(page))
            continue
        operator = page["operator"]
        label = OPERATOR_LABELS[operator]
        section = ""
        service = classify(page["text"])
        buffer: list[str] = []
        current_service = service
        current_section = section
        counter = 0

        def flush() -> None:
            nonlocal buffer, current_service, current_section, counter
            if not buffer:
                return
            block = "\n".join(buffer).strip()
            buffer = []
            if len(block) < 30:
                return
            header = f"[{label} | {current_section or current_service} | p.{page['page']}]\n"
            for piece in split.split_text(block):
                index = counter
                counter += 1
                chunks.append(
                    {
                        "id": f"{operator}-p{page['page']}-c{index}",
                        "text": header + piece.strip(),
                        "operator": operator,
                        "operator_label": label,
                        "service_type": current_service,
                        "segment": SEGMENT_BY_OPERATOR[operator],
                        "section": current_section,
                        "source_document": page["source_document"],
                        "page": page["page"],
                    }
                )

        for line in page["text"].split("\n"):
            if _looks_like_heading(line) and classify(line) != "autre":
                flush()
                current_section = line.strip()
                current_service = classify(line)
            buffer.append(line)
        flush()
    return _merge_small(chunks)


def _merge_small(chunks: list[dict], minimum: int = 320) -> list[dict]:
    """Fusionne les segments trop courts avec le suivant de la même page.

    Une section réduite à un titre et deux lignes ne porte aucun tarif ; seule,
    elle remonte dans la recherche et fait perdre le fil au modèle.
    """
    merged: list[dict] = []
    for chunk in chunks:
        if (
            merged
            and len(chunk["text"]) < minimum
            and merged[-1]["operator"] == chunk["operator"]
            and merged[-1]["page"] == chunk["page"]
            and len(merged[-1]["text"]) < 1600
        ):
            merged[-1]["text"] = merged[-1]["text"] + "\n" + chunk["text"].split("\n", 1)[-1]
            continue
        if len(chunk["text"]) < 120:
            continue
        merged.append(chunk)
    return merged


def load_pages() -> list[dict]:
    pages: list[dict] = []
    for path in sorted(PAGES_DIR.glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            pages.extend(json.loads(line) for line in handle if line.strip())
    if not pages:
        raise RuntimeError("Aucune page extraite : lancez d'abord scripts/build_index.py")
    return pages


def run() -> list[dict]:
    chunks = chunk_pages(load_pages())
    print(f"{len(chunks)} segments produits")
    return chunks
