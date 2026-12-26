"""Interface Streamlit du Telecom AI Advisor.

Lancement :
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import OPERATORS, OPERATOR_LABELS, SERVICE_TYPES  # noqa: E402
from src.rag import answer  # noqa: E402
from src.retrieval import detect_intent, outside_intent, passage_label  # noqa: E402

from src.vectorstore import get_collection  # noqa: E402

st.set_page_config(page_title="Telecom AI Advisor", page_icon="📶", layout="wide")

QUESTIONS = [
    "Quelles sont les offres mobiles proposées par les trois opérateurs ?",
    "Quelles sont les offres data pour entreprises proposées par les trois opérateurs ?",
    "Quelle offre recommandez-vous pour une entreprise ayant besoin d'une connexion "
    "Internet professionnelle ?",
]


def api_key() -> str:
    if os.getenv("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return ""


@st.cache_resource(show_spinner=False)
def collection_count() -> int:
    return get_collection().count()


st.title("Telecom AI Advisor")
st.caption(
    "Assistant de recommandation d'offres télécoms fondé sur les catalogues de "
    "Inwi, Orange Maroc et Maroc Telecom. Les réponses citent les passages utilisés "
    "et ne doivent contenir aucun tarif absent des catalogues."
)

with st.sidebar:
    st.header("Paramètres")
    provider = st.selectbox(
        "Génération",
        ["gemini", "local", "ollama"],
        help="gemini : génération via l'API Google ; local : extraits bruts, sans clé ; "
             "ollama : modèle local.",
    )
    if provider == "gemini" and not api_key():
        st.warning("Aucune clé Gemini détectée : passez en mode local.")
    operators = st.multiselect(
        "Opérateurs",
        options=OPERATORS,
        default=OPERATORS,
        format_func=lambda o: OPERATOR_LABELS[o],
    )
    service_type = st.selectbox(
        "Type de service", ["tous"] + SERVICE_TYPES, index=0
    )
    segment = st.selectbox(
        "Clientèle",
        ["toutes", "grand_public", "entreprise"],
        index=0,
        help="grand_public : particuliers ; entreprise : offres professionnelles.",
    )
    budget = st.slider(
        "Budget mensuel (DH)", min_value=0, max_value=1500, value=0, step=50,
        help="0 = pas de filtre. Le filtre écarte les passages dont le prix dépasse le budget.",
    )
    top_k = st.slider("Passages récupérés", min_value=3, max_value=12, value=8)
    count = collection_count()
    st.caption(f"Index : {count} segments")
    if count == 0:
        st.error("Index vide. Lancez : python scripts/build_index.py --rebuild")

st.subheader("Votre besoin")
cols = st.columns(3)
for col, question in zip(cols, QUESTIONS):
    if col.button(question.split(" ?")[0][:42] + "…", use_container_width=True):
        st.session_state["question"] = question

question = st.text_area(
    "Question",
    value=st.session_state.get("question", QUESTIONS[0]),
    height=90,
)

compare = st.checkbox("Comparer les trois opérateurs", value=len(operators) > 1)

if st.button("Analyser", type="primary"):
    if not question.strip():
        st.stop()
    with st.spinner("Recherche dans les catalogues et rédaction…"):
        result = answer(
            question,
            operator_filter=operators or None,
            service_type=None if service_type == "tous" else service_type,
            segment=None if segment == "toutes" else segment,
            budget=budget or None,
            provider_name=provider,
            k=top_k,
        )

    st.markdown("### Réponse")
    st.markdown(result.text)
    st.caption(f"Génération : {result.provider}")

    if compare and result.comparison:
        st.markdown("### Comparaison des opérateurs")
        rows = []
        for operator, chunk in result.comparison.items():
            if chunk is None:
                rows.append({"Opérateur": OPERATOR_LABELS[operator],
                             "Extrait le plus pertinent": "aucun extrait pertinent",
                             "Page": "—", "Pertinence": 0})
                continue
            label = passage_label(chunk)
            if outside_intent(chunk, detect_intent(question)):
                label = f"{label} (hors du type demandé)"
            rows.append(
                {
                    "Opérateur": chunk.operator_label,
                    "Extrait le plus pertinent": label[:70],
                    "Page": chunk.page,
                    "Pertinence": round(chunk.score, 3),
                }
            )
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption(
            "Ce tableau indique, par opérateur, l'extrait qui répond le mieux à la question. "
            "Les montants sont dans la réponse rédigée, chacun avec sa source : un même extrait "
            "peut couvrir plusieurs offres, un prix isolé y serait ambigu."
        )

    st.markdown("### Sources utilisées")
    for source in result.sources:
        with st.expander(
            f"[{source['ref']}] {source['operator']} — page {source['page']} — "
            f"{source['document']}"
        ):
            st.write(source["excerpt"])
            st.caption(f"Section : {source['section'] or '—'} · score {source['score']}")

    st.session_state["last_result"] = {
        "question": question,
        "answer": result.text,
        "sources": result.sources,
    }
