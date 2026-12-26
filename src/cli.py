"""Ligne de commande : poser une question au conseiller sans l'interface.

Exemples :
    python -m src.cli "Quelles sont les offres mobiles des trois opérateurs ?"
    python -m src.cli "offre internet professionnelle" --budget 400 --provider gemini
"""
from __future__ import annotations

import argparse

from .config import OPERATORS
from .rag import answer
from .providers import wrap
from .retrieval import passage_label


def main() -> None:
    parser = argparse.ArgumentParser(description="Telecom AI Advisor (CLI)")
    parser.add_argument("question")
    parser.add_argument("--operators", nargs="*", default=None, choices=OPERATORS + [None])
    parser.add_argument("--service", default=None,
                        help="mobile | internet | fixe | services | autre")
    parser.add_argument("--segment", default=None, help="grand_public | entreprise")
    parser.add_argument("--budget", type=float, default=None)
    parser.add_argument("--provider", default="local", help="local | gemini | ollama")
    parser.add_argument("--k", type=int, default=8)
    args = parser.parse_args()

    result = answer(
        args.question,
        operator_filter=args.operators,
        service_type=args.service,
        segment=args.segment,
        budget=args.budget,
        provider_name=args.provider,
        k=args.k,
    )

    print("=" * 78)
    print(f"QUESTION : {result.question}")
    print("=" * 78)
    print(wrap(result.text))
    print()
    print("COMPARAISON")
    for operator, chunk in result.comparison.items():
        if chunk is None:
            print(f"  {operator:14s} aucun extrait pertinent pour ce type de service")
            continue
        print(f"  {chunk.operator_label:16s} p.{chunk.page:<3d} "
              f"{passage_label(chunk)}")
    print()
    print("SOURCES")
    for source in result.sources:
        print(f"  [{source['ref']}] {source['operator']} p.{source['page']} "
              f"({source['document']}) — {source['excerpt'][:110]}…")


if __name__ == "__main__":
    main()
