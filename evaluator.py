import pandas as pd
import json
import os

class SearchEvaluator:
    def __init__(self, searcher):

        self.searcher = searcher
        self.ground_truth = {}
        self.queries = {}  # Stocker les requêtes séparément
        self.load_ground_truth()
    
    def load_ground_truth(self, filepath='data/ground_truth.json'):
        """Charge/lit les jugements de pertinence depuis un fichier JSON"""
        try:
            if os.path.exists(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Charger la structure attendue
                if 'queries' in data and 'judgments' in data:
                    self.queries = data['queries']
                    self.ground_truth = data['judgments']
                    print(f"Ground truth chargé: {len(self.queries)} requêtes")
                else:
                    # Ancien format, conversion
                    self.convert_old_format(data)
                
            else:
                print("Fichier ground_truth.json non trouvé. Création d'un exemple...")
                self.create_sample_ground_truth()
                
        except Exception as e:
            print(f"Erreur lors du chargement du ground truth: {e}")
            self.create_sample_ground_truth()
    
    def convert_old_format(self, old_data):
        """Convertit l'ancien format au nouveau format"""
        print("Conversion de l'ancien format...")
        self.queries = {}
        self.ground_truth = {}
        
        for query_id, query_data in old_data.items():
            if isinstance(query_data, dict) and 'query' in query_data:
                self.queries[query_id] = query_data['query']
                # Créer le dictionnaire de jugements
                self.ground_truth[query_id] = {}
                if 'relevant_docs' in query_data:
                    for doc_id in query_data['relevant_docs']:
                        self.ground_truth[query_id][str(doc_id)] = 1.0
            else:
                # Format déjà correct
                self.ground_truth[query_id] = query_data
        
        print("Conversion terminée")
    
    def create_sample_ground_truth(self):
        print("Création automatique d'un ground truth...")
        metadata_file = 'data/metadata.json'
        self.queries = {
            "Q1": "intelligence artificielle et apprentissage automatique",
            "Q2": "sécurité informatique et protection des données",
            "Q3": "impact",
            "Q4": "économie mondiale et développement durable",
            "Q5": "apprentissage automatique et intelligence artificielle"
        }
    
        self.ground_truth = {}
    
        if os.path.exists(metadata_file):
            with open(metadata_file, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            categories = {}
            for item in metadata:
                cat = item.get('category', 'Autre')
                doc_id = str(item['doc_id'])
                categories.setdefault(cat, []).append(doc_id)
    
            # Assigner les documents pertinents selon les catégories ou fallback par défaut
            self.ground_truth['Q1'] = {doc_id: 1.0 for doc_id in categories.get('Technologie', [str(i) for i in range(1,6)])}
            self.ground_truth['Q2'] = {doc_id: 1.0 for doc_id in categories.get('Technologie', [str(i) for i in range(6,11)])}
            self.ground_truth['Q3'] = {doc_id: 1.0 for doc_id in categories.get('Science', [str(i) for i in range(11,16)])}
            self.ground_truth['Q4'] = {doc_id: 1.0 for doc_id in categories.get('Économie', [str(i) for i in range(16,21)])}
            self.ground_truth['Q5'] = {doc_id: 1.0 for doc_id in categories.get('Éducation', [str(i) for i in range(21,26)])}
    
        else:
            # Fallback par défaut
            self.ground_truth['Q1'] = {str(i):1.0 for i in range(1,6)}
            self.ground_truth['Q2'] = {str(i):1.0 for i in range(6,11)}
            self.ground_truth['Q3'] = {str(i):1.0 for i in range(11,16)}
            self.ground_truth['Q4'] = {str(i):1.0 for i in range(16,21)}
            self.ground_truth['Q5'] = {str(i):1.0 for i in range(21,26)}
    
        for q, docs in self.ground_truth.items():
            print(f"{q}: {len(docs)} documents pertinents")
        self.save_ground_truth()

    
    def create_default_ground_truth(self):
        """Crée un ground truth par défaut quand pas de métadonnées"""
        print("Création d'un ground truth par défaut...")
        
        # Requêtes simples
        self.queries = {
                "Q1": "intelligence artificielle et apprentissage automatique",
                "Q2": "sécurité informatique et protection des données",
                "Q3": "impact",
                "Q4": "économie mondiale et développement durable",
                "Q5": "apprentissage automatique et intelligence artificielle"
            }
        
        # Jugements de pertinence par défaut
        self.ground_truth = {
            'Q1': [1, 2, 3, 4, 5],  # documents contenant "film captivant", "scénario"
            'Q2': [6, 7, 8, 9, 10], # documents sur "interprétation des acteurs"
            'Q3': [11, 12, 13, 14, 15], # "réalisation" et "artistique"
            'Q4': [16, 17, 18, 19, 20], # "film d'action", "aventure"
            'Q5': [21, 22, 23, 24, 25]  # "émotion", "touchant"
        }

        
        print("Ground truth par défaut créé")
        self.save_ground_truth()
    
    def save_ground_truth(self, filepath='data/ground_truth.json'):
        """Sauvegarde le ground truth dans un fichier JSON"""
        os.makedirs('data', exist_ok=True)
        
        # Structure unifiée
        data = {
            'queries': self.queries,
            'judgments': self.ground_truth
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"Ground truth sauvegardé dans {filepath}")
    
    def evaluate_query(self, query_id, model='vectorial', k=10):
        """
        Évalue une requête spécifique
        Returns:
            Dictionnaire avec les métriques
        """
        if query_id not in self.queries:
            print(f"Requête {query_id} non trouvée dans les requêtes")
            return None
        
        query_text = self.queries[query_id]
        
        # Obtenir les résultats du système
        if model == 'boolean':
            results = self.searcher.boolean_search(query_text)
            # Pour le booléen, tous les résultats sont considérés sans score
            retrieved_docs = [str(doc_id) for doc_id in results[:k]]
            scores = [1.0] * len(retrieved_docs) if retrieved_docs else []
        else:  # vectorial
            results = self.searcher.vectorial_search(query_text, top_k=k*2)
            retrieved_docs = [str(r['doc_id']) for r in results[:k]]
            scores = [r['score'] for r in results[:k]]
        
        # Ground truth pour cette requête
        gt = self.ground_truth.get(query_id, {})
        
        # Calculer les métriques
        metrics = self.calculate_metrics(retrieved_docs, gt, k)
        
        return {
            'query_id': query_id,
            'query': query_text,
            'model': model,
            'k': k,
            'retrieved_count': len(retrieved_docs),
            **metrics,
            'retrieved_docs': retrieved_docs[:5],
            'scores': scores[:5] if scores else []
        }
    
    def calculate_metrics(self, retrieved_docs, ground_truth, k):
        """Calcule les métriques de base"""
        
        # Nombre total de documents pertinents
        total_relevant = sum(1 for rel in ground_truth.values() if rel > 0.5)
        
        # Nombre de documents pertinents retrouvés
        relevant_retrieved = 0
        for doc_id in retrieved_docs[:k]:
            if doc_id in ground_truth and ground_truth[doc_id] > 0.5:
                relevant_retrieved += 1
        
        # Calcul des métriques
        precision = relevant_retrieved / k if k > 0 else 0
        recall = relevant_retrieved / total_relevant if total_relevant > 0 else 0
        
        # F1-score
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0
        
        # Average Precision (simplifié)
        ap = 0
        cumulative_relevant = 0
        
        for i, doc_id in enumerate(retrieved_docs[:k]):
            if doc_id in ground_truth and ground_truth[doc_id] > 0.5:
                cumulative_relevant += 1
                ap += cumulative_relevant / (i + 1)
        
        ap = ap / total_relevant if total_relevant > 0 else 0
        
        return {
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1_score': round(f1, 4),
            'average_precision': round(ap, 4),
            'relevant_retrieved': relevant_retrieved,
            'total_relevant': total_relevant
        }
    
    def evaluate_model(self, model='vectorial', k_values=[5, 10]):
        """
        Évalue un modèle sur les 5 requêtes de test
        """
        print(f"\n{'='*60}")
        print(f"ÉVALUATION DU MODÈLE {model.upper()}")
        print('='*60)
        
        # Requêtes de test (doivent correspondre au ground truth)
        test_queries = {
                "Q1": "intelligence artificielle et apprentissage automatique",
                "Q2": "sécurité informatique et protection des données",
                "Q3": "impact",
                "Q4": "économie mondiale et développement durable",
                "Q5": "apprentissage automatique et intelligence artificielle"
        }
        
        all_results = []
        
        for query_id, query_text in test_queries.items():
            for k in k_values:
                result = self.evaluate_query(query_id, model, k)
                if result:
                    all_results.append(result)
        
        # Créer un DataFrame avec les résultats
        if all_results:
            df = pd.DataFrame(all_results)
            
            # Calculer les moyennes
            summary = df.groupby(['model', 'k']).agg({
                'precision': 'mean',
                'recall': 'mean', 
                'f1_score': 'mean',
                'average_precision': 'mean'
            }).reset_index()
            
            print("\nRÉSULTATS DÉTAILLÉS :")
            print("-" * 60)
            
            # Afficher les résultats par requête avec plus d'infos
            for query_id in test_queries.keys():
                query_results = df[df['query_id'] == query_id]
                if not query_results.empty:
                    query_text = test_queries[query_id]
                    print(f"\nRequête: {query_text}")
                    for _, row in query_results.iterrows():
                        print(f"  k={row['k']}: P={row['precision']:.3f}, "
                              f"R={row['recall']:.3f}, F1={row['f1_score']:.3f}")
                        print(f"    Documents trouvés: {row['relevant_retrieved']}/{row['total_relevant']}")
            
            print("\nMOYENNES PAR MODÈLE :")
            print("-" * 60)
            for _, row in summary.iterrows():
                print(f"{row['model'].upper()} @{row['k']}: "
                      f"P={row['precision']:.3f}, R={row['recall']:.3f}, "
                      f"F1={row['f1_score']:.3f}, AP={row['average_precision']:.3f}")
            
            return df, summary
        
        return None, None
    
    def compare_models(self, k=10):
        """
        Compare les deux modèles et génère un rapport
        Returns:
            DataFrame de comparaison
        """
        print(f"\n{'='*60}")
        print("COMPARAISON DES MODÈLES")
        print('='*60)
        
        # Évaluer les deux modèles
        vectorial_results, _ = self.evaluate_model('vectorial', [k])
        boolean_results, _ = self.evaluate_model('boolean', [k])
        
        if vectorial_results is not None and boolean_results is not None:
            # Préparer la comparaison
            comparison = []
            
            for query_id in ['Q1', 'Q2', 'Q3', 'Q4', 'Q5']:
                vec_row = vectorial_results[
                    (vectorial_results['query_id'] == query_id) & 
                    (vectorial_results['k'] == k)
                ]
                bool_row = boolean_results[
                    (boolean_results['query_id'] == query_id) & 
                    (boolean_results['k'] == k)
                ]
                
                if not vec_row.empty and not bool_row.empty:
                    vec_data = vec_row.iloc[0]
                    bool_data = bool_row.iloc[0]
                    
                    comparison.append({
                        'query_id': query_id,
                        'query': vec_data['query'],
                        'vectorial_precision': vec_data['precision'],
                        'boolean_precision': bool_data['precision'],
                        'vectorial_recall': vec_data['recall'],
                        'boolean_recall': bool_data['recall'],
                        'vectorial_f1': vec_data['f1_score'],
                        'boolean_f1': bool_data['f1_score']
                    })
            
            if comparison:
                comparison_df = pd.DataFrame(comparison)
                
                # Calculer les moyennes
                avg_comparison = {
                    'Metric': ['Precision', 'Recall', 'F1-Score'],
                    'Vectorial': [
                        comparison_df['vectorial_precision'].mean(),
                        comparison_df['vectorial_recall'].mean(),
                        comparison_df['vectorial_f1'].mean()
                    ],
                    'Boolean': [
                        comparison_df['boolean_precision'].mean(),
                        comparison_df['boolean_recall'].mean(),
                        comparison_df['boolean_f1'].mean()
                    ]
                }
                
                avg_df = pd.DataFrame(avg_comparison)
                
                print("\nCOMPARAISON DÉTAILLÉE PAR REQUÊTE :")
                print("-" * 60)
                print(comparison_df.to_string(index=False))
                
                print("\nMOYENNES GLOBALES :")
                print("-" * 60)
                print(avg_df.to_string(index=False))
                
                # Sauvegarder le rapport
                self.generate_report(comparison_df, avg_df, k)
                
                return comparison_df, avg_df
        
        print("Aucune donnée de comparaison disponible")
        return None, None
    
    def generate_report(self, comparison_df, avg_df, k=10):
        """Génère un rapport d'évaluation complet"""
        import pandas as pd
        report_file = 'data/evaluation_report.txt'
        pd.options.display.float_format = '{:.3f}'.format
    
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("RAPPORT D'ÉVALUATION DU SYSTÈME DE RECHERCHE\n")
            f.write("="*60 + "\n\n")
    
            # 1. Informations générales
            f.write("1. INFORMATIONS GÉNÉRALES\n")
            f.write("-"*40 + "\n")
            f.write(f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Nombre de requêtes testées: {len(self.queries)}\n")
            f.write(f"Profondeur d'évaluation (k): {k}\n")
            f.write(f"Nombre de documents: {len(self.searcher.indexer.doc_ids)}\n\n")
    
            # 2. Requêtes de test
            f.write("2. REQUÊTES DE TEST\n")
            f.write("-"*40 + "\n")
            for query_id, query_text in self.queries.items():
                f.write(f"{query_id}: {query_text}\n")
            f.write("\n")
    
            # 3. Résultats par requête
            f.write("3. RÉSULTATS PAR REQUÊTE\n")
            f.write("-"*40 + "\n")
            f.write(comparison_df.to_string(index=False))
            f.write("\n\n")
    
            # 4. Moyennes globales
            f.write("4. MOYENNES GLOBALES\n")
            f.write("-"*40 + "\n")
            f.write(avg_df.to_string(index=False))
            f.write("\n\n")
    
            # 5. Analyse et interprétation
            f.write("5. ANALYSE ET INTERPRÉTATION\n")
            f.write("-"*40 + "\n")
            f.write("Précision: Proportion de documents pertinents parmi ceux retournés\n")
            f.write("Rappel: Proportion de documents pertinents retrouvés\n")
            f.write("F1-Score: Moyenne harmonique de la précision et du rappel\n\n")
    
            f.write("Observations :\n")
            vec_f1 = avg_df.loc[avg_df['Metric'] == 'F1-Score', 'Vectorial'].values[0]
            bool_f1 = avg_df.loc[avg_df['Metric'] == 'F1-Score', 'Boolean'].values[0]
    
            if vec_f1 > bool_f1:
                f.write(f"- Le modèle vectoriel obtient de meilleures performances que le booléen (F1: {vec_f1:.3f} vs {bool_f1:.3f})\n")
                f.write(f"- Amélioration du F1-score: {vec_f1 - bool_f1:.3f}\n")
                f.write("- La recherche vectorielle est plus adaptée aux requêtes longues ou complexes\n")
                f.write("- La recherche booléenne AND stricte peut être trop restrictive\n")
            elif bool_f1 > vec_f1:
                f.write(f"- Le modèle booléen obtient de meilleures performances que le vectoriel (F1: {bool_f1:.3f} vs {vec_f1:.3f})\n")
                f.write(f"- Amélioration du F1-score: {bool_f1 - vec_f1:.3f}\n")
                f.write("- La recherche booléenne est très efficace pour les requêtes précises\n")
            else:
                f.write("- Les deux modèles ont des performances similaires pour ces requêtes\n")
    
            # 6. Recommandations
            f.write("\n6. RECOMMANDATIONS\n")
            f.write("-"*40 + "\n")
            f.write("1. Utiliser le modèle vectoriel pour les recherches générales ou complexes\n")
            f.write("2. Utiliser le modèle booléen pour les recherches exactes\n")
            f.write("3. Ajuster les opérateurs (AND/OR) selon la nature de la requête\n")
            f.write("4. Améliorer le prétraitement des textes et la normalisation\n")
            f.write("5. Ajouter l'expansion de requêtes ou synonymes pour améliorer le rappel\n")
            f.write("6. Augmenter le nombre de documents pour mieux distinguer les modèles\n")
    
        print(f"\nRapport d'évaluation généré: {report_file}")
