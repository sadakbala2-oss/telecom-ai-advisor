"""Génération de la réponse : Gemini, Ollama, ou mode extractif sans clé.

Le mode extractif existe pour que l'application reste utilisable et vérifiable
sans clé d'API : il ne génère rien, il présente les passages retrouvés et leurs
prix tels quels. Il ne peut donc pas inventer de tarif.
"""
from __future__ import annotations

import os
import textwrap

import requests

from .config import GEMINI_FALLBACKS, GEMINI_MODEL, OLLAMA_MODEL, OLLAMA_URL

SYSTEM_PROMPT = """Tu es un conseiller télécom qui aide une entreprise ou un particulier
à choisir une offre parmi les catalogues de Inwi, Orange Maroc et Maroc Telecom.

Règles absolues :
1. Réponds uniquement avec les informations présentes dans les extraits fournis.
2. N'invente jamais un prix, une capacité, une durée ou une option absents des extraits.
3. Après chaque fait, indique la source entre crochets : [S1], [S2], etc.
4. Si les extraits ne contiennent pas l'information demandée, écris-le clairement
   au lieu de compléter avec des connaissances générales.
5. Quand la question porte sur plusieurs opérateurs, traite les trois séparément,
   puis conclus par une recommandation justifiée. Nomme chaque opérateur une seule
   fois : soit en tête de section, soit dans la phrase, jamais les deux.
6. Google Workspace est une suite collaborative (Gmail, Drive, Meet, Docs) avec un
   volume de stockage par utilisateur : ce n'est pas une offre data. Chez Orange,
   l'offre data est la Business Box 4G+ ; présente Google Workspace comme un
   service cloud complémentaire, jamais comme une offre data.
Réponds en français, en texte structuré court, sans emoji."""


def build_user_prompt(question: str, context: str, budget: float | None) -> str:
    budget_line = (
        f"\nContrainte de budget indiquée par l'utilisateur : {budget:g} DH par mois maximum.\n"
        if budget
        else ""
    )
    return f"""Question : {question}
{budget_line}
Extraits des catalogues :
{context}

Réponds à la question en t'appuyant uniquement sur ces extraits, avec les références [S…]."""


class LocalExtractiveProvider:
    """Mode sans clé : assemble une réponse à partir des passages retrouvés."""

    name = "local (extractif, sans LLM)"

    def answer(self, question: str, chunks, budget: float | None = None) -> str:
        if not chunks:
            return (
                "Aucun passage des catalogues ne correspond à cette question. "
                "Reformulez la demande ou élargissez les filtres."
            )
        by_operator: dict[str, list] = {}
        for chunk in chunks:
            by_operator.setdefault(chunk.operator_label, []).append(chunk)

        lines = [
            "Mode extractif : la réponse ci-dessous reprend les passages retrouvés "
            "dans les catalogues, sans génération. Activez Gemini ou Ollama pour une "
            "réponse rédigée.",
            "",
        ]
        for label, items in by_operator.items():
            lines.append(f"{label} :")
            for chunk in items[:2]:
                price = f"{min(chunk.prices):g} DH" if chunk.prices else "prix non trouvé dans l'extrait"
                snippet = " ".join(chunk.excerpt.split())[:260]
                lines.append(f"  - {price} (p. {chunk.page}) : {snippet}")
            lines.append("")
        if budget:
            lines.append(f"Filtre de budget appliqué : {budget:g} DH par mois.")
        return "\n".join(lines).strip()


class GeminiProvider:
    name = GEMINI_MODEL

    def __init__(self, api_key: str | None = None, model: str = GEMINI_MODEL) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model = model
        if not self.api_key:
            raise RuntimeError(
                "GEMINI_API_KEY absente. Définissez-la dans l'environnement ou dans "
                "Streamlit secrets, ou utilisez le mode local."
            )

    def answer(self, question: str, context: str, budget: float | None = None) -> str:
        from google import genai

        client = genai.Client(api_key=self.api_key)
        prompt = build_user_prompt(question, context, budget)
        models = [self.model] + [m for m in GEMINI_FALLBACKS if m != self.model]
        last_error: Exception | None = None
        for model in models:
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config={"system_instruction": SYSTEM_PROMPT, "temperature": 0.2},
                )
                self.name = model
                return (response.text or "").strip()
            except Exception as error:  # modèle retiré ou surchargé : on essaie le suivant
                last_error = error
                continue
        raise RuntimeError(f"Aucun modèle Gemini disponible : {last_error}")


class OllamaProvider:
    name = OLLAMA_MODEL

    def __init__(self, model: str = OLLAMA_MODEL, url: str = OLLAMA_URL) -> None:
        self.model = model
        self.url = url.rstrip("/")

    def answer(self, question: str, context: str, budget: float | None = None) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0.2},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, context, budget)},
            ],
        }
        response = requests.post(f"{self.url}/api/chat", json=payload, timeout=180)
        response.raise_for_status()
        return response.json()["message"]["content"].strip()


def get_provider(name: str):
    name = (name or "local").lower()
    if name.startswith("gemini"):
        return GeminiProvider()
    if name.startswith("ollama"):
        return OllamaProvider()
    return LocalExtractiveProvider()


def wrap(text: str, width: int = 100) -> str:
    return "\n".join(textwrap.fill(line, width) for line in text.split("\n"))
