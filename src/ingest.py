"""Étape 1 du pipeline : extraction et nettoyage des catalogues PDF.

PyMuPDF sert à deux choses ici :
  - sortir le texte des zones courantes (hors tableaux), bloc par bloc ;
  - détecter les tableaux tarifaires et les sérialiser en Markdown, pour que le
    prix reste sur la même ligne que son libellé.

Sans la seconde partie, un tableau de tarifs se retrouve éclaté en une suite de
nombres sans intitulés, et le modèle ne peut plus rattacher un prix à une offre.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import pymupdf

from .config import CATALOGUE_DIR, CATALOGUES, PAGES_DIR


# --------------------------------------------------------------------------- #
# Nettoyage
# --------------------------------------------------------------------------- #
def _normalise(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def _clean_text(text: str) -> str:
    """Nettoyage léger, sans toucher aux chiffres ni aux unités."""
    text = text.replace("\u00ad", "")            # trait d'union conditionnel
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # césure en fin de ligne
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _repeated_lines(pages: list[list[str]], threshold: float = 0.3) -> set[str]:
    """Lignes qui reviennent sur une grande partie des pages : en-têtes, pieds."""
    if len(pages) < 3:
        return set()
    counts: dict[str, int] = {}
    for lines in pages:
        for line in {_normalise(l) for l in lines if _normalise(l)}:
            counts[line] = counts.get(line, 0) + 1
    return {line for line, n in counts.items() if n >= max(3, threshold * len(pages))}


def _strip_running(lines: list[str], repeated: set[str]) -> list[str]:
    out = []
    for line in lines:
        norm = _normalise(line)
        if not norm:
            continue
        if norm in repeated:
            continue
        if re.fullmatch(r"[-–—\s]*\d{1,3}[-–—\s]*", norm):  # numéro de page seul
            continue
        out.append(line.rstrip())
    return out


# --------------------------------------------------------------------------- #
# Extraction d'une page
# --------------------------------------------------------------------------- #
def _blocks_outside_tables(page: pymupdf.Page, table_rects: list[pymupdf.Rect]) -> list[str]:
    blocks = page.get_text("blocks")  # (x0, y0, x1, y1, texte, n, type)
    kept = []
    for x0, y0, x1, y1, text, *_ in blocks:
        rect = pymupdf.Rect(x0, y0, x1, y1)
        if any(_overlap(rect, tr) > 0.5 for tr in table_rects):
            continue
        kept.append((x0, y0, text))
    kept.sort(key=lambda t: (round(t[1] / 6), t[0]))  # ordre de lecture haut -> bas
    return [t[2] for t in kept]


def _overlap(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    inter = pymupdf.Rect(a) & b
    if inter.is_empty:
        return 0.0
    area = max(a.get_area(), 1e-6)
    return inter.get_area() / area


def _is_toc(text: str) -> bool:
    """Repère les pages de sommaire : suites de titres suivis d'un numéro de page."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) < 5:
        return False
    if "sommaire" in text[:300].lower():
        return True
    numbered = sum(
        1 for l in lines
        if re.search(r"(\d+\s*$|\.{2,}\s*\d+\s*$)", l) and len(l) > 10
    )
    return numbered / len(lines) > 0.28 and "DH" not in text.upper()


def extract_page(page: pymupdf.Page) -> tuple[str, list[str], list[str]]:
    """Renvoie (texte courant, tableaux en Markdown, blocs de texte) pour une page.

    Les blocs sont conserves : sur une brochure tres graphique (Orange), un bloc
    correspond en general a une offre, et c'est la seule facon de garder le prix
    avec son libelle.
    """
    try:
        finder = page.find_tables()
        tables = list(finder.tables)
    except Exception:  # détection impossible sur certaines pages image
        tables = []

    rects = [pymupdf.Rect(t.bbox) for t in tables]
    blocks = _blocks_outside_tables(page, rects)
    parts = list(blocks)

    markdown_tables = []
    for table in tables:
        try:
            md = table.to_markdown()
        except Exception:
            continue
        if md and md.count("|") > 8:  # on ignore les pseudo-tableaux d'une cellule
            markdown_tables.append(md)

    return _clean_text("\n".join(parts)), markdown_tables, blocks


# --------------------------------------------------------------------------- #
# Extraction d'un document
# --------------------------------------------------------------------------- #
def extract_document(pdf_path: Path, operator: str, title: str) -> list[dict]:
    doc = pymupdf.open(pdf_path)
    raw_pages = []
    for page in doc:
        text, tables, blocks = extract_page(page)
        raw_pages.append((text, tables, blocks))

    # Première passe : lignes de chaque page, pour repérer les en-têtes répétés.
    line_pages = [[l for l in text.split("\n")] for text, _, _ in raw_pages]
    repeated = _repeated_lines(line_pages)

    pages = []
    for index, (text, tables, blocks) in enumerate(raw_pages, start=1):
        lines = _strip_running(text.split("\n"), repeated)
        body = _clean_text("\n".join(lines))
        if tables:
            body += "\n\n" + "\n\n".join(tables)
        if len(body) < 40:  # page de couverture, page image
            continue
        if _is_toc(body):  # sommaire : des titres, aucun tarif
            continue
        pages.append(
            {
                "operator": operator,
                "title": title,
                "source_document": pdf_path.name,
                "page": index,
                "text": body,
                "blocks": [_clean_text(b) for b in blocks if len(b.strip()) > 40],
                "has_tables": bool(tables),
            }
        )
    doc.close()
    return pages


def run() -> list[dict]:
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    all_pages: list[dict] = []
    for catalogue in CATALOGUES:
        path = CATALOGUE_DIR / catalogue["file"]
        if not path.exists():
            raise FileNotFoundError(f"Catalogue absent : {path}")
        pages = extract_document(path, catalogue["operator"], catalogue["title"])
        all_pages.extend(pages)
        out = PAGES_DIR / f"{catalogue['operator']}.jsonl"
        with out.open("w", encoding="utf-8") as handle:
            for page in pages:
                handle.write(json.dumps(page, ensure_ascii=False) + "\n")
        print(f"{catalogue['operator_label']:16s} {len(pages):3d} pages extraites")
    return all_pages


if __name__ == "__main__":
    run()
