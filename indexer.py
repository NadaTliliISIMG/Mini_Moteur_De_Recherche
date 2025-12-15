import os
import json
import numpy as np
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
import re


class SimpleIndexer:
    def __init__(self):
        self.boolean_index = defaultdict(set)   # terme => {doc_id1, doc_id2, ...}
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.doc_ids = []
        self.doc_titles = []

        self.french_stopwords = stopwords.words('french')

    def preprocess_text(self, text):
        """Prétraitement simple du texte"""
        text = text.lower()  #Uniformisation (IA = ia)
        text = re.sub(r'[^\w\s]', ' ', text) #Supprime ponctuation
        text = re.sub(r'\d+', ' ', text) #Supprime les chiffres

        tokens = text.split() #Découpe en mots
        tokens = [w for w in tokens if w not in self.french_stopwords] #Supprime mots non informatifs
        tokens = [w for w in tokens if len(w) > 2] #Élimine mots trop courts

        return tokens

    def build_indexes(self, documents_dir='data/documents'):
        """Construit les index booléen et TF-IDF"""
        print("Construction des index...")

        doc_files = sorted([
            f for f in os.listdir(documents_dir)
            if f.startswith('doc_') and f.endswith('.txt')
        ]) #Récupère tous les documents du corpus

        documents = []
        self.doc_ids = []
        self.doc_titles = []
        self.boolean_index.clear()

        for filename in doc_files:
            doc_id = int(filename[4:7])
            filepath = os.path.join(documents_dir, filename)

            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()

            lines = content.split('\n')
            title = lines[0].replace('Titre: ', '')

            content_start = 0
            for i, line in enumerate(lines):
                if '=====' in line:
                    content_start = i + 1
                    break

            text_content = ' '.join(lines[content_start:])

            documents.append(text_content)
            self.doc_ids.append(doc_id)
            self.doc_titles.append(title)

            tokens = self.preprocess_text(text_content)  #Nettoyage
            for token in set(tokens):
                self.boolean_index[token].add(doc_id)

        print("Construction de l'index TF-IDF...")

        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words=self.french_stopwords,
            max_features=1000
        )

        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(documents)

        print("Index construits:")
        print(f"   - Documents: {len(self.doc_ids)}")
        print(f"   - Termes uniques (booléen): {len(self.boolean_index)}")
        print(f"   - Dimensions TF-IDF: {self.tfidf_matrix.shape}")

        return self.boolean_index, self.tfidf_matrix

    def save_indexes(self, output_dir='models'):
        """Sauvegarde les index en JSON"""
        os.makedirs(output_dir, exist_ok=True)

        # Index booléen
        boolean_path = os.path.join(output_dir, 'boolean_index.json')
        with open(boolean_path, 'w', encoding='utf-8') as f:
            json.dump(
                {k: list(v) for k, v in self.boolean_index.items()},
                f, indent=2, ensure_ascii=False
            )       #Conversion set => list (JSON)

        # Index TF-IDF
        tfidf_path = os.path.join(output_dir, 'tfidf_index.json')

        tfidf_data = {
            'vocabulary': {k: int(v) for k, v in self.tfidf_vectorizer.vocabulary_.items()},
            'idf_values': [float(x) for x in self.tfidf_vectorizer.idf_],
            'matrix': self.tfidf_matrix.toarray().tolist(),
            'doc_ids': self.doc_ids,
            'doc_titles': self.doc_titles,
            'feature_names': self.tfidf_vectorizer.get_feature_names_out().tolist()
        }

        with open(tfidf_path, 'w', encoding='utf-8') as f:
            json.dump(tfidf_data, f, indent=2, ensure_ascii=False)

        print("Index sauvegardés dans models/")

    def load_indexes(self, input_dir='models'):
        """Charge les index depuis JSON"""

        # Index booléen
        with open(os.path.join(input_dir, 'boolean_index.json'), 'r', encoding='utf-8') as f:
            boolean_dict = json.load(f)

        self.boolean_index = defaultdict(set)
        for term, docs in boolean_dict.items():
            self.boolean_index[term] = set(docs)

        # Index TF-IDF
        with open(os.path.join(input_dir, 'tfidf_index.json'), 'r', encoding='utf-8') as f:
            tfidf_data = json.load(f)


        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words=self.french_stopwords,
            max_features=1000
        )
        self.tfidf_vectorizer.vocabulary_ = tfidf_data['vocabulary']
        self.tfidf_vectorizer.idf_ = np.array(tfidf_data['idf_values'])

        self.tfidf_matrix = np.array(tfidf_data['matrix'])
        self.doc_ids = tfidf_data['doc_ids']
        self.doc_titles = tfidf_data['doc_titles']

        print(f"Index chargés: {len(self.doc_ids)} documents")
        return True
