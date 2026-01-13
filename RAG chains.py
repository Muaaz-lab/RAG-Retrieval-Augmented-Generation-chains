
import sys
print("Python version:", sys.version)
print("\nAvailable packages:")

import numpy as np
from collections import defaultdict
import math

# Simple TF-IDF implementation
class SimpleTFIDF:
    def __init__(self):
        self.documents = []
        self.word_to_id = {}
        self.id_to_word = {}
        self.doc_freq = defaultdict(int)
        self.num_docs = 0
        
    def fit(self, documents):
        """Create TF-IDF vectors for documents"""
        self.documents = documents
        self.num_docs = len(documents)
        
        # Build vocabulary
        all_words = set()
        for doc in documents:
            words = self._tokenize(doc)
            all_words.update(words)
        
        # Create word mapping
        for i, word in enumerate(sorted(all_words)):
            self.word_to_id[word] = i
            self.id_to_word[i] = word
        
        # Calculate document frequency
        for doc in documents:
            words = set(self._tokenize(doc))
            for word in words:
                self.doc_freq[word] += 1
        
        # Create TF-IDF vectors
        self.tfidf_vectors = []
        for doc in documents:
            words = self._tokenize(doc)
            word_count = defaultdict(int)
            for word in words:
                word_count[word] += 1
            
            # Create TF-IDF vector
            vector = np.zeros(len(self.word_to_id))
            total_words = len(words)
            
            for word, count in word_count.items():
                if word in self.word_to_id:
                    tf = count / total_words
                    idf = math.log((self.num_docs + 1) / (self.doc_freq[word] + 1)) + 1
                    vector[self.word_to_id[word]] = tf * idf
            
            # Normalize
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector = vector / norm
            self.tfidf_vectors.append(vector)
        
        return self
    
    def _tokenize(self, text):
        """Simple tokenizer"""
        # Convert to lowercase and split
        return text.lower().split()
    
    def query(self, query_text, top_k=2):
        """Find most similar documents to query"""
        # Create query vector
        words = self._tokenize(query_text)
        word_count = defaultdict(int)
        for word in words:
            word_count[word] += 1
        
        query_vector = np.zeros(len(self.word_to_id))
        total_words = len(words)
        
        for word, count in word_count.items():
            if word in self.word_to_id:
                tf = count / total_words if total_words > 0 else 0
                idf = math.log((self.num_docs + 1) / (self.doc_freq.get(word, 0) + 1)) + 1
                query_vector[self.word_to_id[word]] = tf * idf
        
        # Normalize query vector
        norm = np.linalg.norm(query_vector)
        if norm > 0:
            query_vector = query_vector / norm
        
        # Calculate similarities
        similarities = []
        for i, doc_vector in enumerate(self.tfidf_vectors):
            similarity = np.dot(query_vector, doc_vector)
            similarities.append((similarity, i))
        
        # Sort by similarity
        similarities.sort(reverse=True)
        
        # Return top k results
        results = []
        for similarity, idx in similarities[:top_k]:
            results.append({
                'document': self.documents[idx],
                'similarity': similarity,
                'index': idx
            })
        
        return results

# Step 3: Use the simple TF-IDF search
print("\n=== SIMPLE RAG SYSTEM (OFFLINE) ===")

# Your WWE documents
docs = [
    "Becky Lynch: 5-time WWE Women's Champion, known as The Man, from Ireland",
    "Rhea Ripley: Current WWE Women's Champion, 6 feet tall, from Australia, powerhouse wrestler",
    "Bianca Belair: RAW Women's Champion, holds longest reign, incredibly strong",
    "Charlotte Flair: 14-time women's champion, considered one of the greatest",
    "Bayley: Longest reigning SmackDown Women's Champion, leader of Damage CTRL"
]

# Create search engine
search_engine = SimpleTFIDF()
search_engine.fit(docs)

# Define query function
def answer_query(query, top_k=2):
    print(f"\nQuery: {query}")
    print("-" * 50)
    
    # Get relevant documents
    results = search_engine.query(query, top_k=top_k)
    
    # Display results
    print(f"Found {len(results)} relevant documents:")
    for i, result in enumerate(results, 1):
        print(f"\nDocument {i} (Similarity: {result['similarity']:.3f}):")
        print(f"  {result['document']}")
    
    # Generate simple answer (without LLM)
    print("\n" + "="*50)
    print("SIMPLE ANSWER (based on retrieved documents):")
    print("-" * 50)
    
    # Extract key information
    champions = []
    for result in results:
        doc = result['document']
        # Simple extraction of names and titles
        if "Becky" in doc:
            champions.append("Becky Lynch: Multiple-time champion, known as 'The Man'")
        if "Rhea" in doc:
            champions.append("Rhea Ripley: Current champion, 6 feet tall powerhouse")
        if "Bianca" in doc:
            champions.append("Bianca Belair: Current RAW champion with long reign")
        if "Charlotte" in doc:
            champions.append("Charlotte Flair: 14-time champion, considered one of the best")
        if "Bayley" in doc:
            champions.append("Bayley: Longest reigning SmackDown champion")
    
    # Create response
    response = "Based on the available information:\n"
    for champ in champions:
        response += f"• {champ}\n"
    
    # For comparison queries
    if "vs" in query.lower() or "wins" in query.lower():
        response += "\nCOMPARISON:\n"
        if "becky" in query.lower() and "rhea" in query.lower():
            response += "Becky Lynch vs Rhea Ripley would be a close match.\n"
            response += "Becky has more championship experience (5-time champ).\n"
            response += "Rhea has size advantage (6 feet tall) and is current champion.\n"
            response += "Based on stats, Rhea might have a slight edge due to current momentum."
    
    return response

# Test queries
queries = [
    "Who is Becky Lynch?",
    "Tell me about Rhea Ripley",
    "Who wins: Becky Lynch vs Rhea Ripley?",
    "Who are the top WWE women champions?"
]

for query in queries:
    answer = answer_query(query)
    print(answer)
    print("\n" + "="*80 + "\n")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    
    print("\n=== USING SKLEARN (IF AVAILABLE) ===")
    
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(docs)
    
    query_text = "Becky Lynch vs Rhea Ripley"
    query_vec = vectorizer.transform([query_text])
    
    similarities = cosine_similarity(query_vec, tfidf_matrix)
    
    print(f"Query: {query_text}")
    print("\nMost similar documents:")
    for idx in similarities.argsort()[0][-2:][::-1]:
        print(f"\nSimilarity: {similarities[0][idx]:.3f}")
        print(f"Document: {docs[idx]}")
        
except ImportError:
    print("scikit-learn not available, using our simple TF-IDF implementation")

print("\n=== SAVING RESULTS ===")
with open('wwe_rag_results.txt', 'w') as f:
    f.write("WWE RAG System Results\n")
    f.write("=" * 50 + "\n\n")
    
    for query in queries:
        f.write(f"Query: {query}\n")
        f.write("-" * 40 + "\n")
        
        results = search_engine.query(query, top_k=2)
        for result in results:
            f.write(f"• {result['document']} (score: {result['similarity']:.3f})\n")
        f.write("\n")

print("Results saved to 'wwe_rag_results.txt'")