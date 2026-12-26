"""Configuration centrale du projet Telecom AI Advisor."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
CATALOGUE_DIR = DATA_DIR / "catalogues"
PAGES_DIR = DATA_DIR / "pages"
CHROMA_DIR = DATA_DIR / "chroma"
DOCS_DIR = ROOT / "docs"

COLLECTION_NAME = "offres_telecom"

# Les trois catalogues fournis, avec leur opérateur et leur libellé lisible.
CATALOGUES = [
    {
        "file": "inwi_tarifs_b2c_2026.pdf",
        "operator": "inwi",
        "operator_label": "Inwi",
        "title": "Brochure tarifaire Mobile & Internet (B2C)",
    },
    {
        "file": "orange_catalogue_b2b.pdf",
        "operator": "orange",
        "operator_label": "Orange Maroc",
        "title": "Catalogue des offres B2B",
    },
    {
        "file": "maroc_telecom_catalogue_entreprises_2026.pdf",
        "operator": "maroc_telecom",
        "operator_label": "Maroc Telecom",
        "title": "Catalogue des offres Entreprises 2026",
    },
]

OPERATORS = ["inwi", "orange", "maroc_telecom"]
OPERATOR_LABELS = {c["operator"]: c["operator_label"] for c in CATALOGUES}

# Types de service utilisés comme métadonnée de filtrage.
SERVICE_TYPES = ["mobile", "internet", "fixe", "entreprise", "services", "autre"]

# Embeddings : modèle multilingue (les catalogues sont en français).
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Découpage.
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150

# Génération.
DEFAULT_PROVIDER = os.getenv("RAG_PROVIDER", "local")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
# Modèles essayés dans l'ordre si le premier n'est plus servi par l'API.
GEMINI_FALLBACKS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-flash-latest"]
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

TOP_K = int(os.getenv("TOP_K", "8"))
