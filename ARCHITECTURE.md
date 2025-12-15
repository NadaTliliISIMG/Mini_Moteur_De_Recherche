ARCHITECTURE DU PROJET
1. Diagramme de l'architecture
projet_index/
│
├─ data/
│   ├─ documents/          # Corpus de documents textuels
│   ├─ metadata.json       # Métadonnées (id, source, catégorie, etc.)
│   └─ ground_truth.json   # Jugements de pertinence
│
├─ models/
│   ├─ boolean_index.json  # Index inversé booléen
│   └─ tfidf_index.json    # Index TF-IDF
│
├─ data_collector.py       # Collecte des documents
├─ indexer.py              # Prétraitement + indexation
├─ searcher.py             # Recherche (Booléen & Vectoriel)
├─ evaluator.py            # Évaluation du système
├─ main.py                 # Interface CLI
├─ requirements.txt        # Dépendances
└─ README.md               # Documentation


Flux de traitement :

Collecte => Indexation => Recherche => Évaluation

2. Explication des modules

~data_collector.py :

    Collecte au moins 50 documents
    
    Sources : fichiers locaux ou dataset public
    
    Nettoyage et sauvegarde dans data/documents/
    
    Génération de metadata.json

~indexer.py :
Prétraitement :

    Tokenisation
    
    Normalisation (minuscules, ponctuation)
    
    Suppression des stop-words

Construction :

    Index inversé (modèle booléen)
    
    Matrice TF-IDF (modèle vectoriel)
    
    Sauvegarde des index dans models/

~searcher.py :
Implémentation de :

    Recherche booléenne (AND / OR)
    
    Recherche vectorielle (TF-IDF + cosine similarity)
    
    Retourne les top-K documents avec score

~evaluator.py :

    Gestion des requêtes de test
    
    Chargement de ground_truth.json
    
    Calcul des métriques :
        
        Précision
        
        Rappel
        
        F1-score
        
        Average Precision
        
    Comparaison des modèles

~main.py :

    Interface en ligne de commande (CLI)
    
    Menu interactif :
    
        Collecte
        
        Indexation
        
        Recherche
        
        Évaluation

3. Choix techniques et technologies utilisées

Langage :

    Python 3

Bibliothèques principales :
    
    scikit-learn : TF-IDF, similarité cosinus
    
    pandas : tableaux de résultats et statistiques
    
    numpy : calculs numériques
    
    nltk : stop-words et prétraitement
    
    json / os : gestion des fichiers

Modèles de RI implémentés :

    Modèle Booléen
    
    Modèle Vectoriel (TF-IDF)
    => Comparaison des performances

Stockage :

    Documents : fichiers texte

    Index : fichiers JSON
    
    Évaluation : JSON + rapport texte