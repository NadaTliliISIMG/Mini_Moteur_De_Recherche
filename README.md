# Mini-moteur de recherche en Python

## 1. Présentation
Mini-moteur de recherche capable d’indexer et rechercher des documents textuels avec deux modèles :
- Booléen
- Vectoriel (TF-IDF + similarité cosinus)

Évaluation des performances avec précision, rappel et F1-score.

---

## 2. Structure du projet

projet_index/
│
├─ data/
│ ├─ documents/ # Corpus
│ ├─ metadata.json # Métadonnées
│ └─ ground_truth.json # Jugements de pertinence
│
├─ models/
│ ├─ boolean_index.json 
│ ├─ tfidf_index.json 
│ └─ 
├─ data_collector.py # Collecte des documents
├─ indexer.py # Indexation
├─ searcher.py # Recherche
├─ evaluator.py # Évaluation
├─ main.py # Interface CLI
├─ requirements.txt # Dépendances
└─ README.md # Documentation



## 3. Installation

git clone <URL_DU_REPO>
cd <nom_du_repo>
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
pip install -r requirements.txt

## 4. Utilisation
Collecte des documents
    python data_collector.py --mode local   # ou --mode web
Indexation
    python indexer.py
Recherche
    python searcher.py
Évaluation
    python evaluator.py
    
## 5. Requêtes de test
Données locales :

Q1: intelligence artificielle et apprentissage automatique
Q2: sécurité informatique et protection des données
Q3: impact
Q4: économie mondiale et développement durable
Q5: apprentissage automatique et intelligence artificielle

Données web :

Q1: film captivant et scénario bien écrit
Q2: interprétation des acteurs performance
Q3: réalisation direction artistique cinématographique
Q4: film d'action suspense et aventure
Q5: émotion ressenti touchant poignant