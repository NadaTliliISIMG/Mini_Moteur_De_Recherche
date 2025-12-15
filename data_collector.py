import os
import json
from datasets import load_dataset
import nltk
nltk.download('punkt')
nltk.download('stopwords')

class DataCollector:
    def __init__(self):
        self.documents = [] #contient le texte des documents
        self.metadata = [] #contient les infos descriptives (id, source, catégorie..)
        
    def collect_french_web(self, num_docs=50):

        print(f"Collecte de {num_docs} documents en français depuis le web...")
        dataset = load_dataset("allocine", split="train")

        self.documents = []
        self.metadata = []

        for i, item in enumerate(dataset):
            if i >= num_docs:
                break

            text = item.get("review", "")
            if not text:
                continue

            doc_id = i + 1
            title = text[:50].strip().replace("\n", " ") + "..."

            # Construire le document
            doc_info = {
                "id": doc_id,
                "title": title,
                "content": text,
                "source": "HuggingFace Allociné (FR)",
                "length": len(text),
            }
            self.documents.append(doc_info)

            # Métadonnées simples
            self.metadata.append({
                "doc_id": doc_id,
                "title": title,
                "source": "Allociné Dataset",
                "url": "https://huggingface.co/datasets/allocine",
                "category": "Allociné",
                "length": len(text),
            })

        print(f" {len(self.documents)} documents français collectés depuis le web")
        return self.documents
    
    def collect_from_web(self, num_docs=50):  #Garantit que le projet fonctionne sans Internet
        print(f"Tentative de téléchargement depuis le web...")
        
        try:
            print("Utilisation du dataset local...")
            return self.collect_local_dataset(num_docs)
        except:
            print("Utilisation du dataset 20 Newsgroups...")
            return self.collect_french_web(num_docs)
    
    
    def collect_local_dataset(self, num_docs=50):
        print(f"Création d'un dataset local de {num_docs} documents...")

        domains = {
            'Technologie': [
                "L'intelligence artificielle transforme l'industrie par ses algorithmes avancés.",
                "La technologie blockchain assure une sécurité maximale pour les transactions.",
                "Le cloud computing révolutionne le stockage des données informatiques.",
                "L'Internet des Objets connecte les appareils physiques entre eux.",
                "La cybersécurité est essentielle pour protéger les données sensibles.",
                "Le machine learning permet aux systèmes d'apprendre de manière autonome.",
                "Les big data nécessitent des outils d'analyse sophistiqués.",
                "La réalité virtuelle change profondément l'expérience utilisateur.",
                "Les chatbots utilisent le traitement du langage naturel.",
                "La 5G accélère considérablement la connectivité mobile."
            ],
            'Science': [
                "Le réchauffement climatique est un phénomène global préoccupant pour notre planète.",
                "Les découvertes en génétique ouvrent de nouvelles possibilités médicales.",
                "La physique quantique révolutionne l'informatique avec ses concepts novateurs.",
                "Les énergies renouvelables sont l'avenir énergétique de notre monde.",
                "L'exploration spatiale continue de progresser chaque année.",
                "La recherche sur le climat montre un réchauffement global significatif.",
                "Les neurosciences étudient le fonctionnement complexe du cerveau.",
                "La biologie synthétique crée de nouvelles formes de vie artificielles.",
                "La chimie verte réduit l'impact environnemental des processus.",
                "L'astronomie découvre régulièrement de nouvelles exoplanètes lointaines."
            ],
            'Économie': [
                "La cryptomonnaie devient de plus en plus populaire sur les marchés financiers.",
                "Les marchés financiers sont souvent volatiles et imprévisibles.",
                "L'économie circulaire réduit les déchets et favorise le recyclage.",
                "Les startups innovent dans tous les secteurs d'activité économique.",
                "Le commerce électronique continue de croître à un rythme soutenu.",
                "Les monnaies digitales des banques centrales émergent progressivement.",
                "L'investissement durable gagne en importance auprès des investisseurs.",
                "La finance décentralisée change le système bancaire traditionnel.",
                "L'automatisation affecte l'emploi dans de nombreux secteurs.",
                "L'économie de partage se développe rapidement à travers le monde."
            ],
            'Santé': [
                "La santé mentale reçoit de plus en plus d'attention dans notre société.",
                "Les vaccins ont sauvé des millions de vies à travers l'histoire.",
                "La télémédecine permet des consultations médicales à distance.",
                "Les traitements personnalisés améliorent les résultats des patients.",
                "La santé mentale est essentielle au bien-être général des individus.",
                "Les wearables surveillent la santé des personnes en continu.",
                "L'intelligence artificielle aide au diagnostic médical précis.",
                "La recherche sur le cancer progresse régulièrement chaque année.",
                "La prévention est souvent meilleure que le traitement médical.",
                "La nutrition affecte directement la santé et le bien-être."
            ],
            'Éducation': [
                "L'apprentissage en ligne se généralise dans les institutions éducatives.",
                "Les compétences digitales sont essentielles pour le futur professionnel.",
                "L'éducation personnalisée améliore les résultats scolaires des élèves.",
                "Les MOOCs permettent un accès universel à l'éducation de qualité.",
                "La réalité augmentée aide à l'apprentissage des concepts complexes.",
                "Les compétences soft sont de plus en plus valorisées par les employeurs.",
                "L'éducation continue tout au long de la vie devient une nécessité.",
                "Les jeux sérieux rendent l'apprentissage plus attrayant et efficace.",
                "L'intelligence artificielle peut personnaliser les parcours d'apprentissage.",
                "La collaboration internationale enrichit l'éducation et la recherche."
            ]
        }
        
        doc_id = 1
        for domain, texts in domains.items():
            for i, text in enumerate(texts):
                if doc_id > num_docs:
                    break
                    
                # Créer un document avec plus de contenu
                content = text * 2 + " " + text.replace(".", " de manière significative.") + " " + text
                title = f"{domain} - Document {doc_id}"
                
                doc_info = {
                    'id': doc_id,
                    'title': title,
                    'content': content,
                    'source': f'Dataset Local - {domain}',
                    'length': len(content),
                    'category': domain
                }
                
                self.documents.append(doc_info)
                self.metadata.append({
                    'doc_id': doc_id,
                    'title': title,
                    'source': 'Local Dataset',
                    'url': 'N/A',
                    'category': domain,
                    'length': len(content),
                    'keywords': text.split()[:5]  # Ajouter quelques mots-clés
                })
                
                doc_id += 1
        
        print(f" {len(self.documents)} documents créés")
        return self.documents
    
    def save_documents(self, output_dir='data/documents'):
        """Sauvegarde les documents dans des fichiers texte"""
        os.makedirs(output_dir, exist_ok=True)
        
        for doc in self.documents:
            filename = f"doc_{doc['id']:03d}.txt"
            filepath = os.path.join(output_dir, filename)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(f"Titre: {doc['title']}\n")
                f.write(f"Source: {doc['source']}\n")
                f.write(f"Longueur: {doc['length']} caractères\n")
                f.write("=" * 50 + "\n")
                f.write(doc['content'])
        
        # Sauvegarder les métadonnées
        metadata_file = os.path.join('data', 'metadata.json')
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)
        
        print(f" Documents sauvegardés dans {output_dir}/")
        print(f" Métadonnées sauvegardées dans {metadata_file}")
        return len(self.documents)

if __name__ == "__main__":
    collector = DataCollector()
    collector.collect_local_dataset(50)
    collector.save_documents()