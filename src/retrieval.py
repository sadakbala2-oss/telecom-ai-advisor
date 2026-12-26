"""Étape 3 : recherche dans la base vectorielle, avec filtres et budget."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import OPERATORS, TOP_K
from .vectorstore import get_collection

STOPWORDS = {
    "les", "des", "une", "aux", "pour", "avec", "dans", "sur", "par", "est", "sont",
    "quel", "quels", "quelle", "quelles", "que", "qui", "proposent", "propose",
    "offre", "offres", "trois", "operateurs", "operateur", "entreprise", "entreprises",
    "besoin", "ayant", "recommande", "recommandez", "connexion", "plus", "leur",
}


def _fold(text: str) -> str:
    import unicodedata

    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def _tokens(text: str) -> set[str]:
    raw = re.findall(r"[a-z0-9]{3,}", _fold(text))
    return {t for t in raw if t not in STOPWORDS}


def lexical_score(question: str, text: str) -> float:
    """Part des mots de la question présents dans le passage (0 à 1)."""
    wanted = _tokens(question)
    if not wanted:
        return 0.0
    return len(wanted & _tokens(text)) / len(wanted)


PRICE_RE = re.compile(
    r"(\d{1,3}(?:[ \u00a0\.]\d{3})*(?:,\d{1,2})?|\d+(?:,\d{1,2})?)\s*"
    r"(?:DH|Dhs|DHS|Dh|MAD)\b",
    re.IGNORECASE,
)


@dataclass
class Chunk:
    id: str
    text: str
    operator: str
    operator_label: str
    page: int
    section: str
    service_type: str
    source_document: str
    score: float = 0.0
    prices: list[float] = field(default_factory=list)

    @property
    def excerpt(self) -> str:
        return self.text.split("\n", 1)[-1].strip()


def parse_prices(text: str) -> list[float]:
    values = []
    for raw in PRICE_RE.findall(text):
        cleaned = raw.replace(" ", "").replace("\u00a0", "").replace(".", "").replace(",", ".")
        try:
            value = float(cleaned)
        except ValueError:
            continue
        if 1 <= value <= 100000:
            values.append(value)
    return sorted(set(values))


def _to_chunk(hit_id: str, text: str, meta: dict, score: float) -> Chunk:
    chunk = Chunk(
        id=hit_id,
        text=text,
        operator=meta.get("operator", ""),
        operator_label=meta.get("operator_label", ""),
        page=int(meta.get("page", 0)),
        section=meta.get("section", ""),
        service_type=meta.get("service_type", ""),
        source_document=meta.get("source_document", ""),
        score=score,
    )
    chunk.prices = parse_prices(text)
    return chunk


def search(
    question: str,
    operators: list[str] | None = None,
    service_type: str | None = None,
    segment: str | None = None,
    budget: float | None = None,
    k: int = TOP_K,
) -> list[Chunk]:
    collection = get_collection()
    intent = detect_intent(question)
    where = _where(operators, service_type, segment)
    result = collection.query(
        query_texts=[question],
        n_results=max(k * 4, 20),
        where=where or None,
    )
    chunks = []
    for hit_id, text, meta, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        chunk = _to_chunk(hit_id, text, meta, 1 - float(distance))
        # Recherche hybride : la similarité vectorielle seule remonte des pages
        # voisines du sujet sans le chiffre attendu ; le recouvrement lexical
        # replace les passages qui parlent vraiment de la question.
        chunk.score = 0.65 * chunk.score + 0.35 * lexical_score(question, chunk.text)
        if intent and chunk.service_type == intent:
            chunk.score += 0.12  # le passage parle du bon type de service
        chunks.append(chunk)
    chunks.sort(key=lambda c: c.score, reverse=True)

    # Un tableau tarifaire est souvent decoupe en un segment distinct de la
    # description de la meme page : la page remonte par sa prose, le tableau
    # reste au fond du classement et le prix n'arrive jamais dans le contexte.
    # On remonte donc, juste apres le passage qui l'a fait connaitre, le
    # segment chiffre de la meme page.
    seen = {c.id for c in chunks}
    promoted: list[Chunk] = []
    for candidate in chunks[:5]:
        for sibling in _siblings_with_prices(collection, candidate):
            if sibling.id in seen:
                continue
            seen.add(sibling.id)
            sibling.score = max(candidate.score - 0.001, 0.0)
            promoted.append(sibling)
    if promoted:
        chunks = sorted(chunks + promoted, key=lambda c: c.score, reverse=True)

    if budget:
        chunks = apply_budget(chunks, budget)
    return chunks[:k]


# Un besoin "connexion Internet professionnelle" peut être couvert par une offre
# classée internet (fibre, ADSL, liaison louée) ou par une offre fixe (Business
# Box). On accepte donc plusieurs types par intention.
INTENTS = [
    ("internet", r"internet|fibre|adsl|connexion|box|debit|liaison", {"internet", "fixe"}),
    ("mobile", r"mobile|forfait|appel|sms|data|4g|5g", {"mobile"}),
    ("fixe", r"fixe|ligne fixe|telephone", {"fixe", "internet"}),
    ("services", r"cloud|datacenter|microsoft 365|google workspace|securite", {"services"}),
]


def detect_intent(question: str) -> str | None:
    """Type de service vise par la question, pour privilegier les bons passages."""
    low = _fold(question)
    for service, pattern, _ in INTENTS:
        if re.search(pattern, low):
            return service
    return None


def intent_services(question: str) -> set[str] | None:
    """Types de service acceptables pour cette question."""
    low = _fold(question)
    for _, pattern, services in INTENTS:
        if re.search(pattern, low):
            return services
    return None


def _siblings_with_prices(collection, chunk: Chunk) -> list[Chunk]:
    """Autres segments de la meme page qui portent un prix explicite."""
    try:
        result = collection.get(
            where={"$and": [{"operator": chunk.operator}, {"page": chunk.page}]}
        )
    except Exception:
        return []
    out = []
    for hit_id, text, meta in zip(
        result.get("ids", []), result.get("documents", []), result.get("metadatas", [])
    ):
        if hit_id == chunk.id:
            continue
        sibling = _to_chunk(hit_id, text, meta, chunk.score)
        if sibling.prices:
            out.append(sibling)
    return out


def _where(operators, service_type, segment) -> dict:
    clauses = []
    if operators:
        clauses.append({"operator": {"$in": operators}})
    if service_type:
        clauses.append({"service_type": service_type})
    if segment:
        clauses.append({"segment": segment})
    if not clauses:
        return {}
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def apply_budget(chunks: list[Chunk], budget: float) -> list[Chunk]:
    """Garde les segments dont le prix le plus bas est dans le budget.

    Un segment sans prix explicite est conservé : le budget filtre les offres
    chiffrées, il ne doit pas supprimer une description utile.
    """
    kept = []
    for chunk in chunks:
        if not chunk.prices or min(chunk.prices) <= budget:
            kept.append(chunk)
    return kept


def compare(question: str, k_per_operator: int = 4, **kwargs) -> dict[str, list[Chunk]]:
    """Interroge la base opérateur par opérateur pour une comparaison équitable."""
    results: dict[str, list[Chunk]] = {}
    for operator in OPERATORS:
        results[operator] = search(question, operators=[operator], k=k_per_operator, **kwargs)
    return results


GENERIC_SECTIONS = {"mobile", "internet", "fixe", "services", "autre", ""}

GLUED = ((r"\bDH(TTC|HT)\b", r"DH \1"), (r"\bDhs(HT|TTC)\b", r"Dhs \1"))
INVISIBLE = re.compile(r"[\u00ad\u200b\u200c\u200d\u200e\u200f\ufeff\x00-\x1f\x7f]")


def clean_label(text: str, limit: int = 56) -> str:
    """Intitulé lisible : sans balise, sans pipe de tableau, coupé sur un mot."""
    import html

    value = re.sub(r"<br\s*/?>", " ", text or "", flags=re.IGNORECASE)
    value = html.unescape(value)
    for pattern, replacement in GLUED:
        value = re.sub(pattern, replacement, value)
    value = INVISIBLE.sub("", value)
    value = value.replace("\\", " ").replace("|", " ")
    value = value.replace("[", " ").replace("]", " ").replace("*", " ")
    value = value.replace("\u2022", " ").replace("\u2013", "-")
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"^(Ex\s*:\s*)", "", value.strip(" .;:,·-\u2014()"))
    if not value:
        return ""
    if len(value) > limit:
        cut = value[:limit]
        while cut and not cut[-1].isalnum():
            cut = cut[:-1]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        words = cut.split()
        while words and len(words[-1]) <= 2:
            words.pop()
        value = " ".join(words).rstrip(" .,;:-") + "\u2026"
    return value


def has_section(chunk: Chunk) -> bool:
    section = (chunk.section or "").strip()
    return bool(section) and section.lower() not in GENERIC_SECTIONS


def passage_label(chunk: Chunk) -> str:
    """Intitulé lisible d'un passage : sa section, sinon le début de son texte.

    L'intitulé de section hérite parfois de la page précédente ("mobile" sur une
    page fibre) : dans ce cas on montre le contenu, qui ne ment pas. Les extraits
    de tableaux sont nettoyés (balises, pipes, entités) et coupés sur un mot.
    """
    if has_section(chunk):
        cleaned = clean_label(chunk.section)
        if len(cleaned.split()) >= 2:
            return cleaned
    return clean_label(" ".join(chunk.excerpt.split()))


def price_label(chunk: Chunk | None) -> str:
    """Fourchette de prix relevée dans un passage, sans extrapolation."""
    if chunk is None:
        return "aucun extrait pertinent"
    if not chunk.prices:
        return "non chiffré dans l'extrait"
    if len(chunk.prices) == 1:
        return f"{chunk.prices[0]:g} DH"
    return f"{chunk.prices[0]:g} – {chunk.prices[-1]:g} DH"


OFFER_WORDS = re.compile(
    r"forfait|offre|abonnement|box|pass|fibre|adsl|internet|forfait|illimit", re.IGNORECASE
)


def _intent_pattern(service: str | None):
    for name, pattern, _ in INTENTS:
        if name == service:
            return re.compile(pattern)
    return None


def best_offer(chunks: list[Chunk], prefer: str | None = None) -> Chunk | None:
    """Le passage le plus pertinent qui décrit une offre chiffrée.

    Un tarif isolé (une ligne de roaming, un prix de SIM) ne décrit pas une
    offre : on exige un mot d'offre en plus d'un prix, et on préfère un passage
    qui porte réellement un montant. Si aucun extrait ne relève du type de
    service demandé, on montre le meilleur passage disponible plutôt que rien :
    c'est à l'affichage de dire qu'il sort du type demandé (outside_intent).
    """
    if not chunks:
        return None
    if prefer:
        pattern = _intent_pattern(prefer)
        if pattern is not None:
            # On juge sur le texte du passage, pas sur la metadonnee de section :
            # une page "fibre" mal etiquetee reste une page fibre.
            matching = [c for c in chunks if pattern.search(_fold(c.excerpt))]
            if matching:
                chunks = matching
    offers = [c for c in chunks if OFFER_WORDS.search(c.excerpt)]
    candidates = offers or chunks
    priced = [c for c in candidates if c.prices]
    return priced[0] if priced else candidates[0]


def outside_intent(chunk: Chunk | None, prefer: str | None) -> bool:
    """Vrai quand l'extrait retenu ne relève pas du type de service demandé."""
    if chunk is None or not prefer:
        return False
    pattern = _intent_pattern(prefer)
    if pattern is None:
        return False
    return pattern.search(_fold(chunk.excerpt)) is None


def dedupe(chunks: list[Chunk]) -> list[Chunk]:
    seen, out = set(), []
    for chunk in chunks:
        key = (chunk.operator, chunk.page, chunk.excerpt[:120])
        if key in seen:
            continue
        seen.add(key)
        out.append(chunk)
    return out
