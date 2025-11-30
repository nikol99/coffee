
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import openai

class TZRAGSystem:
    def __init__(self):
        self.model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
        self.index = None
        self.documents = []
        
    def load_tz_sections(self):
        """Загрузка и разбивка ТЗ на блоки"""
        sections = [
            {
                "id": 1,
                "title": "Основания для разработки",
                "content": "Основанием для разработки является приказ Генерального директора...",
                "type": "administrative"
            },
            {
                "id": 2, 
                "title": "Назначение разработки",
                "content": "Система предназначена для автоматизации процессов приема...",
                "type": "functional"
            },
        ]
        return sections
    
    def vectorize_documents(self):
        """Векторизация документов"""
        sections = self.load_tz_sections()
        
        texts = [f"{section['title']} {section['content']}" for section in sections]
        embeddings = self.model.encode(texts)

        with open('tz_vectors.npy', 'wb') as f:
            np.save(f, embeddings)
        
        with open('tz_documents.json', 'w', encoding='utf-8') as f:
            json.dump(sections, f, ensure_ascii=False, indent=2)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype('float32'))
        
        faiss.write_index(self.index, 'tz_index.faiss')
        
    def search_similar(self, query, k=3):
        """Поиск похожих разделов"""
        query_embedding = self.model.encode([query])
        distances, indices = self.index.search(query_embedding.astype('float32'), k)
        
        with open('tz_documents.json', 'r', encoding='utf-8') as f:
            sections = json.load(f)
            
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(sections):
                results.append({
                    'section': sections[idx],
                    'distance': distances[0][i]
                })
                
        return results
    
    def generate_with_rag(self, query):
        """Генерация ответа с использованием RAG"""
        similar_sections = self.search_similar(query)
        
        context = "\n".join([
            f"Раздел: {result['section']['title']}\nСодержание: {result['section']['content'][:200]}..."
            for result in similar_sections
        ])
        
        prompt = f"""
        На основе следующих разделов ТЗ ответь на вопрос:
        
        Контекст:
        {context}
        
        Вопрос: {query}
        
        Ответ:
        """
        response = self.call_llm_api(prompt)
        return response
    
    def call_llm_api(self, prompt):
        """Заглушка для вызова LLM API"""
        return "Ответ на основе контекста ТЗ"

if __name__ == "__main__":
    rag_system = TZRAGSystem()
    rag_system.vectorize_documents()

    result = rag_system.generate_with_rag("Какие требования к времени обработки заказа?")
    print(result)