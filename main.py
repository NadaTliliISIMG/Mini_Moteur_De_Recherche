import os
import time
from data_collector import DataCollector
from indexer import SimpleIndexer
from searcher import SimpleSearcher

class SimpleSearchEngine:
    def __init__(self):
        self.indexer = SimpleIndexer()
        self.searcher = None
    
    def collect_data(self):
        """Étape 1: Collecter les données"""
        print("\n" + "="*50)
        print("ÉTAPE 1: COLLECTE DES DONNÉES")
        print("="*50)
        
        collector = DataCollector()
        
        print("\nOptions de collecte:")
        print("1. Dataset local ")
        print("2. Dataset du web ")
        
        choix = input("\nVotre choix (1-2): ").strip()
        
        if choix == '1':
            collector.collect_local_dataset(50)
        else:
            collector.collect_french_web(50)
        
        num_docs = collector.save_documents()
        print(f"\n{num_docs} documents collectés et sauvegardés")
        return num_docs
    
    def build_index(self):
        """Étape 2: Construire les index"""
        print("\n" + "="*50)
        print("ÉTAPE 2: CONSTRUCTION DES INDEX")
        print("="*50)
        
        # Vérifier si les documents existent
        if not os.path.exists('data/documents'):
            print("Aucun document trouvé. Veuillez d'abord collecter des données.")
            return False
        
        # Construire les index
        self.indexer.build_indexes()
        self.indexer.save_indexes()
        
        # Initialiser le chercheur
        self.searcher = SimpleSearcher(self.indexer)
        
        print("\nIndex construits avec succès!")
        return True
    
    def load_index(self):
        """Charger les index existants"""
        if os.path.exists('models/boolean_index.json'):
            self.indexer.load_indexes()
            self.searcher = SimpleSearcher(self.indexer)
            print("Index chargés depuis le disque")
            return True
        else:
            print("Aucun index trouvé. Veuillez d'abord construire les index.")
            return False
    
    def search_boolean(self, query):
        """Recherche booléenne"""
        print(f"\nRecherche booléenne: '{query}'")
        print("-" * 40)
        
        start_time = time.time()
        results = self.searcher.boolean_search(query, operator='AND')
        elapsed = time.time() - start_time
        
        if results:
            print(f"{len(results)} résultats trouvés en {elapsed:.3f}s")
            for doc_id in results[:10]:  # Limiter à 10 résultats
                # Trouver l'index du document
                if doc_id in self.indexer.doc_ids:
                    idx = self.indexer.doc_ids.index(doc_id)
                    title = self.indexer.doc_titles[idx]
                else:
                    title = f"Document {doc_id}"
                    
                print(f"\n  Document {doc_id}: {title}")
                snippet = self.searcher.get_document_content(doc_id)
                print(f"     {snippet}")
        else:
            print(" Aucun résultat trouvé")
        
        return results
    
    def search_vectorial(self, query):
        """Recherche vectorielle"""
        print(f"\n Recherche vectorielle (TF-IDF): '{query}'")
        print("-" * 40)
        
        start_time = time.time()
        results = self.searcher.vectorial_search(query, top_k=10)
        elapsed = time.time() - start_time
        
        if results:
            print(f" {len(results)} résultats trouvés en {elapsed:.3f}s")
            for i, result in enumerate(results, 1):
                print(f"\n  {i}.  Document {result['doc_id']}: {result['title']}")
                print(f"     ⭐ Score: {result['score']:.4f}")
                snippet = self.searcher.get_document_content(result['doc_id'])
                print(f"     {snippet}")
        else:
            print(" Aucun résultat trouvé")
        
        return results
    
    def interactive_mode(self):
        """Mode interactif simple"""
        print("\n" + "="*50)
        print("MODE INTERACTIF DE RECHERCHE")
        print("="*50)
        print("\nCommandes:")
        print("  /b [requête]  - Recherche booléenne")
        print("  /v [requête]  - Recherche vectorielle")
        print("  /exit         - Quitter")
        print("\nExemples:")
        print("  /b intelligence artificielle")
        print("  /v blockchain security")
        print("  /exit")
        
        while True:
            user_input = input("\n> ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == '/exit':
                print("Au revoir!")
                break
            
            elif user_input.lower().startswith('/b '):
                query = user_input[3:].strip()
                if query:
                    self.search_boolean(query)
                else:
                    print(" Veuillez entrer une requête")
            
            elif user_input.lower().startswith('/v '):
                query = user_input[3:].strip()
                if query:
                    self.search_vectorial(query)
                else:
                    print(" Veuillez entrer une requête")
            
            else:
                print(" Commande non reconnue. Utilisez /b, /v ou /exit")
    
    def evaluate_system(self):
        """Étape 4: Évaluer le système"""
        print("\n" + "="*50)
        print("ÉTAPE 4: ÉVALUATION DU SYSTÈME")
        print("="*50)
        
        if self.searcher is None:
            if not self.load_index():
                print(" Veuillez d'abord construire les index (option 2)")
                return
        
        try:
            # Importer l'évaluateur ici pour éviter les problèmes d'import circulaire
            from evaluator import SearchEvaluator
            evaluator = SearchEvaluator(self.searcher)
            
            print("\nOptions d'évaluation:")
            print("1. Évaluer le modèle booléen")
            print("2. Évaluer le modèle vectoriel")
            print("3. Comparer les deux modèles et générer un rapport")
            print("4. Retour au menu principal")
            
            choix = input("\nVotre choix (1-4): ").strip()
            
            if choix == '1':
                evaluator.evaluate_model('boolean')
                
            elif choix == '2':
                evaluator.evaluate_model('vectorial')
                
            elif choix == '3':
                comparison_df, avg_df = evaluator.compare_models()
                if comparison_df is not None and avg_df is not None:
                    print("\n Comparaison terminée!")
                    print(f" Rapport généré dans: data/evaluation_report.txt")
                    
                    # Afficher un résumé
                    print("\n RÉSUMÉ DES RÉSULTATS:")
                    print("-" * 40)
                    print("Moyennes globales sur 5 requêtes:")
                    print(f"  Précision booléenne:  {avg_df.loc[avg_df['Metric'] == 'Precision', 'Boolean'].values[0]:.3f}")
                    print(f"  Précision vectorielle: {avg_df.loc[avg_df['Metric'] == 'Precision', 'Vectorial'].values[0]:.3f}")
                    print(f"  Rappel booléen:        {avg_df.loc[avg_df['Metric'] == 'Recall', 'Boolean'].values[0]:.3f}")
                    print(f"  Rappel vectoriel:      {avg_df.loc[avg_df['Metric'] == 'Recall', 'Vectorial'].values[0]:.3f}")
                    print(f"  F1-Score booléen:      {avg_df.loc[avg_df['Metric'] == 'F1-Score', 'Boolean'].values[0]:.3f}")
                    print(f"  F1-Score vectoriel:    {avg_df.loc[avg_df['Metric'] == 'F1-Score', 'Vectorial'].values[0]:.3f}")
                    
            elif choix == '4':
                print("Retour au menu principal...")
                return
                
            else:
                print(" Choix invalide")
                
        except ImportError as e:
            print(f" Erreur: Le module d'évaluation n'est pas disponible: {e}")
            print("   Assurez-vous que evaluator.py existe dans le même répertoire")
        except Exception as e:
            print(f" Erreur lors de l'évaluation: {e}")
    

def main():
    print("\n" + "="*50)
    print("MINI MOTEUR DE RECHERCHE WEB")
    print("="*50)
    print("\nDeux modèles: Booléen et Vectoriel (TF-IDF)")
    print("50+ documents automatiques")

    
    engine = SimpleSearchEngine()
    
    while True:
        print("\n" + "="*50)
        print("MENU PRINCIPAL")
        print("="*50)
        print("1. Collecter des données (50 documents)")
        print("2. Construire les index")
        print("3. Recherche booléenne")
        print("4. Recherche vectorielle")
        print("5. Mode interactif")
        print("6. Évaluer le système")
        print("7. Quitter")
        
        choix = input("\nVotre choix (1-7): ").strip()
        
        if choix == '1':
            engine.collect_data()
        
        elif choix == '2':
            if os.path.exists('data/documents'):
                engine.build_index()
            else:
                print(" Veuillez d'abord collecter des données (option 1)")
        
        elif choix == '3':
            if engine.searcher is None:
                if not engine.load_index():
                    continue
            
            query = input("\nEntrez votre requête booléenne: ").strip()
            if query:
                engine.search_boolean(query)
        
        elif choix == '4':
            if engine.searcher is None:
                if not engine.load_index():
                    continue
            
            query = input("\nEntrez votre requête vectorielle: ").strip()
            if query:
                engine.search_vectorial(query)
        
        elif choix == '5':
            if engine.searcher is None:
                if not engine.load_index():
                    continue
            engine.interactive_mode()
        
        elif choix == '6':
            engine.evaluate_system()
              
        elif choix == '7':
            print("\n" + "="*50)
            print("Au revoir !")
            print("="*50)
            break
        
        else:
            print(" Choix invalide. Veuillez choisir un nombre entre 1 et 7")

if __name__ == "__main__":
    main()