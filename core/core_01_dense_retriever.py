# core/01_dense_retriever.py
"""
Dense Retriever using Sentence Transformers and FAISS
This is your "Detective Dense" - understands meaning, not just keywords
"""

import json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from typing import List, Dict, Tuple
from config import config


class DenseRetriever:
    """
    Dense retrieval uses embeddings to find semantically similar documents.
    
    How it works:
    1. Convert all documents to vector embeddings
    2. Store in FAISS index for fast similarity search
    3. At query time, embed the query and find nearest neighbors
    """
    
    def __init__(self, documents: List[Dict]):
        self.documents = documents
        self.model = SentenceTransformer(config.embedding_model)
        self.index = None
        self.doc_embeddings = None
        
        self._build_index()
    
    def _build_index(self):
        """Build FAISS index from document embeddings"""
        print("🔨 Building dense index...")
        
        # Create text to embed (combine title and content for better representation)
        texts = [f"{doc['title']}. {doc['content']}" for doc in self.documents]
        
        # Generate embeddings
        self.doc_embeddings = self.model.encode(
            texts, 
            show_progress_bar=False,
            normalize_embeddings=True  # Important for cosine similarity
        )
        
        # Create FAISS index (using IndexFlatIP for inner product = cosine similarity when normalized)
        dimension = self.doc_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(self.doc_embeddings.astype('float32'))
        
        print(f"✅ Dense index built with {len(self.documents)} documents")
    
    def retrieve(self, query: str, top_k: int = None) -> List[Tuple[Dict, float]]:
        """
        Retrieve most similar documents to query.
        
        Returns: List of (document, similarity_score) tuples
        """
        if top_k is None:
            top_k = config.top_k_dense
        
        # Embed the query
        query_embedding = self.model.encode(
            [query], 
            show_progress_bar=False,
            normalize_embeddings=True
        )
        
        # Search in FAISS
        scores, indices = self.index.search(
            query_embedding.astype('float32'), 
            top_k
        )
        
        # Format results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:  # FAISS returns -1 for empty slots
                results.append((self.documents[idx], float(score)))
        
        return results


# Quick test
if __name__ == "__main__":
    # Load sample data
    with open("data/sample_docs.json") as f:
        docs = json.load(f)
    
    # Create retriever
    retriever = DenseRetriever(docs)
    
    # Test query
    query = "How do transformers work?"
    results = retriever.retrieve(query, top_k=3)
    
    print(f"\n🔍 Query: '{query}'")
    print("=" * 50)
    for doc, score in results:
        print(f"Score: {score:.4f} | {doc['title']}")
        print(f"Content: {doc['content'][:100]}...\n")