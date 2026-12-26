"""Étape 3 (suite) : assemblage du contexte, appel du modèle, sources affichées."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .config import OPERATORS, TOP_K
from .providers import LocalExtractiveProvider, get_provider
from .retrieval import Chunk, best_offer, compare, dedupe, detect_intent, search


OPERATOR_NAMES = ["Maroc Telecom", "Orange Maroc", "Inwi"]


def dedupe_operator_names(text: str) -> str:
    """Supprime le nom d'operateur ecrit deux fois de suite.

    Le modele ouvre parfois une section sur "Inwi" puis reprend "Inwi propose..." :
    le nom apparait alors deux fois. On garde la premiere occurrence.
    """
    for name in OPERATOR_NAMES:
        escaped = re.escape(name)
        text = re.sub(rf"^({escaped})\s*:?\s*\n+\s*\1\b", r"\1", text, flags=re.M)
        text = re.sub(rf"\b{escaped}\s+{escaped}\b", name, text)
    return text


@dataclass
class Answer:
    question: str
    text: str
    sources: list[dict]
    chunks: list[Chunk]
    provider: str
    comparison: dict[str, Chunk | None]

    def sources_table(self) -> list[dict]:
        return self.sources


def build_context(chunks: list[Chunk]) -> tuple[str, list[dict]]:
    """Numérote les passages [S1]…[Sn] et prépare le tableau des sources."""
    blocks, sources = [], []
    for index, chunk in enumerate(chunks, start=1):
        label = f"S{index}"
        blocks.append(
            f"[{label}] Opérateur : {chunk.operator_label} | Page {chunk.page} | "
            f"Section : {chunk.section or chunk.service_type}\n{chunk.excerpt}"
        )
        sources.append(
            {
                "ref": label,
                "operator": chunk.operator_label,
                "page": chunk.page,
                "section": chunk.section,
                "document": chunk.source_document,
                "score": round(chunk.score, 3),
                "excerpt": " ".join(chunk.excerpt.split())[:400],
            }
        )
    return "\n\n".join(blocks), sources


def answer(
    question: str,
    operator_filter: list[str] | None = None,
    service_type: str | None = None,
    segment: str | None = None,
    budget: float | None = None,
    provider_name: str = "local",
    k: int = TOP_K,
) -> Answer:
    provider = get_provider(provider_name)
    intent = service_type or detect_intent(question)

    if operator_filter and len(operator_filter) == 1:
        chunks = search(
            question,
            operators=operator_filter,
            service_type=service_type,
            segment=segment,
            budget=budget,
            k=k,
        )
        comparison = {operator_filter[0]: best_offer(chunks, intent)}
    elif operator_filter:
        grouped = compare(
            question,
            k_per_operator=max(2, k // len(operator_filter)),
            service_type=service_type,
            segment=segment,
            budget=budget,
        )
        chunks = dedupe([c for op in operator_filter for c in grouped.get(op, [])])
        comparison = {op: best_offer(grouped.get(op, []), intent) for op in operator_filter}
    else:
        grouped = compare(
            question,
            k_per_operator=max(2, k // len(OPERATORS)),
            service_type=service_type,
            segment=segment,
            budget=budget,
        )
        chunks = dedupe([c for op in OPERATORS for c in grouped.get(op, [])])
        comparison = {op: best_offer(grouped.get(op, []), intent) for op in OPERATORS}

    chunks = sorted(chunks, key=lambda c: c.score, reverse=True)
    context, sources = build_context(chunks)

    if isinstance(provider, LocalExtractiveProvider):
        text = provider.answer(question, chunks, budget)
    else:
        text = dedupe_operator_names(provider.answer(question, context, budget))

    return Answer(
        question=question,
        text=text,
        sources=sources,
        chunks=chunks,
        provider=provider.name,
        comparison=comparison,
    )
