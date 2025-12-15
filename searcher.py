import numpy as np
import os
from sklearn.metrics.pairwise import cosine_similarity

class SimpleSearcher:
    def __init__(self, indexer):
        self.indexer = indexer
    
    def boolean_search(self, query, operator='AND'):
        """
        Recherche booléenne simple
        Opérateurs: AND, OR
        """
        tokens = self.indexer.preprocess_text(query) #Même prétraitement que les documents pour la cohérence index / requête
    
        if not tokens:
            return []   #Requête vide => aucun résultat
    
        operator = operator.upper()
    
        # ---------- OR ----------
        if operator == 'OR':
            result_set = set()
            for token in tokens:
                if token in self.indexer.boolean_index:
                    result_set.update(self.indexer.boolean_index[token])
    
        # ---------- AND ----------
        elif operator == 'AND':
            result_set = None
            for token in tokens:
                if token in self.indexer.boolean_index:
                    if result_set is None:
                        result_set = self.indexer.boolean_index[token].copy()
                    else:
                        result_set = result_set.intersection(
                            self.indexer.boolean_index[token]
                        )
                else:
                    return []  # AND strict => vide
    
        else:
            raise ValueError(f"Opérateur non supporté: {operator}")
    
        results = sorted(result_set) if result_set else [] #Retourne une liste d’IDs de documents
        return results

    
    def vectorial_search(self, query, top_k=10):
        """
        Recherche vectorielle avec TF-IDF
        """
        # Transformer la requête
        query_vector = self.indexer.tfidf_vectorizer.transform([query]) #Même espace vectoriel que les documents
        
        # Calculer la similarité cosinus
        similarities = cosine_similarity(query_vector, self.indexer.tfidf_matrix)
        
        # Obtenir les indices triés par similarité
        sorted_indices = np.argsort(similarities[0])[::-1] #Tri décroissant des scores => Ranking automatique
        
        # Créer les résultats
        results = []
        for idx in sorted_indices[:top_k]:
            doc_id = self.indexer.doc_ids[idx]
            score = float(similarities[0][idx])
            title = self.indexer.doc_titles[idx]
            #Évite les documents non pertinents
            if score > 0:  # Ne garder que les résultats non nuls
                results.append({
                    'doc_id': doc_id,
                    'title': title,
                    'score': score
                })
        
        return results
    
    #afficher un extrait de doc dans l'affichage
    def get_document_content(self, doc_id, documents_dir='data/documents'):
        """Récupère le contenu d'un document"""
        filename = f"doc_{doc_id:03d}.txt"
        filepath = os.path.join(documents_dir, filename)
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Extraire un extrait (premières 200 caractères)
            lines = content.split('\n')
            for i, line in enumerate(lines):
                if '=====' in line:
                    full_content = ' '.join(lines[i+1:])
                    snippet = full_content[:200] + '...' if len(full_content) > 200 else full_content
                    return snippet
            
            return content[:200] + '...' if len(content) > 200 else content
        except:
            return "Contenu non disponible"