# Telecom AI Advisor

Mini-projet du module Intelligence Artificielle — Génie Réseaux et Télécommunications, ENSA Safi, 2026-2027.

L'application lit les catalogues commerciaux d'Inwi, d'Orange Maroc et de Maroc Telecom, retrouve les passages qui répondent à une question posée en français et rédige une réponse en citant les passages utilisés, avec l'opérateur, le document et la page. Aucun prix n'est inventé : le modèle ne peut citer qu'un tarif présent dans les extraits, et un test vérifie que chaque nombre de la réponse figure bien dans les passages récupérés.

## Principe de la solution

Posé une question en français, l'application répond uniquement à partir des trois catalogues fournis. Chaque phrase de la réponse indique l'opérateur, le document et la page dont elle vient, et les passages utilisés sont affichés sous la réponse avec leur pertinence.

Les trois PDF sont extraits page par page et nettoyés, puis découpés en segments qui gardent leurs métadonnées (opérateur, type de service, clientèle, document, page). Ces segments sont indexés dans une base vectorielle ChromaDB à l'aide d'un modèle d'embeddings multilingue. Une question est encodée de la même façon : les segments les plus proches sont récupérés, filtrés, puis transmis au modèle, qui ne rédige qu'à partir d'eux et cite chaque passage sous la forme [S1], [S2]…

L'application s'utilise de deux façons : l'interface Streamlit, avec les filtres opérateur, type de service, clientèle et budget mensuel, ou la ligne de commande pour une question unique.

## Prérequis

Python 3.10 ou plus récent. L'index vectoriel n'est pas versionné, il se construit au premier lancement (une à deux minutes, téléchargement du modèle d'embeddings compris).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Lancement

```bash
python scripts/build_index.py --rebuild      # construit l'index à partir des trois PDF
streamlit run app/streamlit_app.py           # interface, http://localhost:8501
```

Ligne de commande :

```bash
python -m src.cli "Quelles sont les offres mobiles des trois opérateurs ?" --provider gemini
python -m src.cli "internet professionnel" --budget 400 --service internet
```

Sans clé `GEMINI_API_KEY`, l'application reste utilisable en mode extractif : elle affiche les passages retrouvés et leurs prix sans rédiger de réponse.

## Structure

```
app/                  interface Streamlit
data/catalogues/      les trois catalogues PDF fournis
scripts/              construction de l'index
docs/                 scénarios de test, captures, figures
src/                  pipeline RAG (extraction, découpage, recherche, génération)
tests/                scénarios de test
```
