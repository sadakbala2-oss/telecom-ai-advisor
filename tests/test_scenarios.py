"""Les trois scénarios de test obligatoires du mini-projet.

Le script exécute les trois questions, enregistre les réponses et vérifie que
chaque prix cité dans la réponse figure bien dans les passages récupérés.

    python tests/test_scenarios.py                # génération Gemini
    python tests/test_scenarios.py --provider local
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import OPERATOR_LABELS, OPERATORS  # noqa: E402
from src.rag import answer  # noqa: E402
from src.retrieval import detect_intent, outside_intent, passage_label  # noqa: E402

QUESTIONS = [
    (
        "Q1 — Offres mobiles des trois opérateurs",
        "Quelles sont les offres mobiles proposées par les trois opérateurs ?",
    ),
    (
        "Q2 — Offres data pour entreprises",
        "Quelles sont les offres data pour entreprises proposées par les trois opérateurs ?",
    ),
    (
        "Q3 — Connexion Internet professionnelle",
        "Quelle offre recommandez-vous pour une entreprise ayant besoin d'une connexion "
        "Internet professionnelle ?",
    ),
]

# On compare des nombres, pas des montants avec devise : dans les tableaux, le
# prix est souvent seul dans sa cellule, sans "DH" collé derrière.
NUMBER = re.compile(r"\d+(?:[ \u00a0\.]\d{3})*(?:,\d{1,2})?")


def numbers(text: str) -> set[str]:
    out = set()
    for raw in NUMBER.findall(text):
        cleaned = raw.replace(" ", "").replace("\u00a0", "").replace(".", "").replace(",", ".")
        if len(cleaned) >= 2:  # on ignore les 0-9 isolés (numéros de page, indices)
            out.add(cleaned)
    return out


REF = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def ungrounded(answer_text: str, chunks, question: str = "",
               allowed: set[str] | None = None) -> list[str]:
    """Nombres cités dans la réponse qui n'apparaissent dans aucun passage récupéré.

    Les nombres de la question (un budget par exemple) viennent de l'utilisateur,
    pas des catalogues : ils sont exclus du contrôle.
    """
    context = " ".join(c.text for c in chunks)
    known = numbers(context)
    asked = numbers(question) | (allowed or set())
    return sorted(p for p in numbers(answer_text) if p not in known and p not in asked)


def ungrounded_by_citation(answer_text: str, chunks, question: str = "",
                           allowed: set[str] | None = None) -> list[str]:
    """Nombres cités qui ne figurent pas dans le passage de leur propre [Sn].

    Chaque phrase est lue avec les références qu'elle porte : un montant n'est
    accepté que s'il apparaît dans l'un des passages cités dans cette phrase,
    pas seulement quelque part dans le contexte envoyé au modèle.
    """
    by_ref = {f"S{index}": chunk for index, chunk in enumerate(chunks, start=1)}
    asked = numbers(question) | (allowed or set())
    problems: list[str] = []
    for sentence in _sentences(answer_text):
        refs: list[str] = []
        for group in REF.findall(sentence):
            refs += [part.strip() for part in group.split(",")]
        cited = [by_ref[ref] for ref in refs if ref in by_ref]
        if not cited:
            continue
        known = numbers(" ".join(chunk.text for chunk in cited))
        for value in numbers(sentence):
            if value not in known and value not in asked:
                problems.append(f"{value} (cité {', '.join(refs)})")
    return sorted(set(problems))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--out", default=str(ROOT / "docs" / "scenarios.md"))
    args = parser.parse_args()

    if args.provider == "gemini" and not os.getenv("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY absente : utilisez --provider local")

    lines = ["# Scénarios de test", ""]
    ok = True
    for title, question in QUESTIONS:
        result = answer(question, operator_filter=OPERATORS, provider_name=args.provider, k=9)
        bad = ungrounded(result.text, result.chunks, question)
        bad_cited = ungrounded_by_citation(result.text, result.chunks, question)
        ok = ok and not bad and not bad_cited

        print("=" * 78)
        print(title)
        print("=" * 78)
        print(result.text[:1200])
        print(f"-- non traçables (contexte) : {bad or 'aucun'}")
        print(f"-- non traçables (citation) : {bad_cited or 'aucun'}")
        for operator in OPERATORS:
            chunk = result.comparison.get(operator)
            where = f"p.{chunk.page}" if chunk else "aucun extrait pertinent"
            print(f"   {OPERATOR_LABELS[operator]:16s} {where}")

        lines += [f"## {title}", "", f"**Question.** {question}", "", "**Réponse.**", "",
                  result.text, "", "| Opérateur | Extrait le plus pertinent | Page |",
                  "|---|---|---|"]
        intent = detect_intent(question)
        for operator in OPERATORS:
            chunk = result.comparison.get(operator)
            if chunk is None:
                lines.append(f"| {OPERATOR_LABELS[operator]} | aucun extrait pertinent | — |")
                continue
            section = passage_label(chunk).replace("|", "/")[:60]
            if outside_intent(chunk, intent):
                section = f"{section} (hors du type demandé)"
            lines.append(f"| {chunk.operator_label} | {section} | {chunk.page} |")
        lines += ["", "**Sources.**", ""]
        for source in result.sources:
            lines.append(
                f"- [{source['ref']}] {source['operator']}, page {source['page']} "
                f"({source['document']}) : {source['excerpt'][:220]}…"
            )
        lines += ["", f"*Nombres non traçables dans les passages récupérés : "
                      f"{', '.join(bad) if bad else 'aucun'}*",
                  f"*Nombres non traçables dans le passage de leur propre source : "
                  f"{', '.join(bad_cited) if bad_cited else 'aucun'}*", ""]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"\nRapport de test écrit dans {args.out}")
    print("Tous les nombres cités sont traçables, y compris source par source."
          if ok else "ATTENTION : des nombres non traçables subsistent.")


if __name__ == "__main__":
    main()
